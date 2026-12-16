// Package enhancer rewrites prompts with a remote OpenAI-compatible LLM that the user chose.
// The URL comes from the browser, so every request is guarded: only operator-approved
// hosts, never local, loopback or metadata addresses, the checked address is pinned, and
// redirects are not followed.
package enhancer

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
)

var ErrDisabled = errors.New("remote prompt enhancement is off: no approved hosts (labd -enhancer-hosts)")

var metadata = []net.IP{
	net.ParseIP("169.254.169.254"), net.ParseIP("169.254.170.2"),
	net.ParseIP("100.100.100.200"), net.ParseIP("fd00:ec2::254"),
}

// Blocked ranges: "this network", IPv4 link-local (cloud metadata and credential services, and
// podman's pasta maps 169.254.1.2 to the host loopback), NAT64 and 6to4.
var tunnels = []*net.IPNet{mustCIDR("0.0.0.0/8"), mustCIDR("169.254.0.0/16"), mustCIDR("64:ff9b::/96"), mustCIDR("2002::/16")}

func mustCIDR(s string) *net.IPNet { _, n, _ := net.ParseCIDR(s); return n }

type Guard struct {
	Hosts         []string // approved host names
	LoopbackPorts []int    // development only: loopback is allowed on these ports
	local         func() []net.IP
}

func normalHost(h string) string { return strings.TrimSuffix(strings.ToLower(h), ".") }

// SameOrigin reports whether two URLs have the same scheme, host and port. The stored API key
// only goes to the origin it was saved for.
func SameOrigin(a, b string) bool {
	ua, errA := url.Parse(a)
	ub, errB := url.Parse(b)
	port := func(u *url.URL) string {
		if p := u.Port(); p != "" {
			return p
		}
		return map[string]string{"http": "80", "https": "443"}[u.Scheme]
	}
	return errA == nil && errB == nil && ua.Scheme == ub.Scheme &&
		normalHost(ua.Hostname()) == normalHost(ub.Hostname()) && port(ua) == port(ub)
}

// CheckURL checks the form of a base URL and that its host is approved. It does no DNS lookup.
func (g *Guard) CheckURL(raw string) error {
	if len(raw) == 0 || len(raw) > 2048 || strings.ContainsAny(raw, "\\?# \t\r\n") {
		return errors.New("the URL must be HTTP(S), without credentials, query or fragment")
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil {
		return errors.New("the URL must be HTTP(S), without credentials, query or fragment")
	}
	if p := u.Port(); p != "" {
		if n, err := strconv.Atoi(p); err != nil || n < 1 || n > 65535 {
			return errors.New("the URL has a bad port")
		}
	}
	if len(g.Hosts) == 0 {
		return ErrDisabled
	}
	if !slices.ContainsFunc(g.Hosts, func(h string) bool { return normalHost(h) == normalHost(u.Hostname()) }) {
		return fmt.Errorf("host %s is not approved (approved: %s)", u.Hostname(), strings.Join(g.Hosts, ", "))
	}
	return nil
}

func (g *Guard) localIPs() []net.IP {
	if g.local != nil {
		return g.local()
	}
	var ips []net.IP
	addrs, _ := net.InterfaceAddrs()
	for _, a := range addrs {
		if n, ok := a.(*net.IPNet); ok {
			ips = append(ips, n.IP)
		}
	}
	return ips
}

// checkIP refuses addresses of this machine, loopback, multicast, IPv4 link-local and cloud metadata.
// IPv6 link-local is allowed: mDNS names such as enhancer.example often resolve to fe80:: only.
func (g *Guard) checkIP(ip net.IP, port int) error {
	if v4 := ip.To4(); v4 != nil {
		ip = v4
	}
	if ip.IsLoopback() && slices.Contains(g.LoopbackPorts, port) {
		return nil
	}
	blocked := ip.IsLoopback() || ip.IsUnspecified() || ip.IsMulticast() ||
		slices.ContainsFunc(metadata, ip.Equal) || slices.ContainsFunc(g.localIPs(), ip.Equal) ||
		slices.ContainsFunc(tunnels, func(n *net.IPNet) bool { return n.Contains(ip) })
	if blocked {
		return fmt.Errorf("address %s is local, loopback or metadata and not allowed", ip)
	}
	return nil
}

// dial resolves the host, checks every address and connects to a checked one only.
func (g *Guard) dial(ctx context.Context, network, addr string) (net.Conn, error) {
	host, portText, err := net.SplitHostPort(addr)
	if err != nil {
		return nil, err
	}
	port, _ := strconv.Atoi(portText)
	name := normalHost(host)
	hostname, _ := os.Hostname()
	if (name == "localhost" || strings.HasSuffix(name, ".localhost") || name == normalHost(hostname)) &&
		!slices.Contains(g.LoopbackPorts, port) {
		return nil, fmt.Errorf("host %s is this machine", host)
	}
	addrs, err := net.DefaultResolver.LookupIPAddr(ctx, host)
	if err != nil || len(addrs) == 0 {
		return nil, fmt.Errorf("host %s could not be resolved", host)
	}
	for _, a := range addrs { // one bad address is enough to refuse: DNS answers can rotate
		if err := g.checkIP(a.IP, port); err != nil {
			return nil, err
		}
	}
	var dialer net.Dialer
	var last error
	for _, a := range addrs {
		conn, err := dialer.DialContext(ctx, network, net.JoinHostPort(a.String(), portText)) // keeps the zone of fe80::
		if err == nil {
			return conn, nil
		}
		last = err
	}
	return nil, last
}
