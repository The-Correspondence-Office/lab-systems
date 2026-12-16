package api

import (
	"net/http"
	"strings"
	"testing"
)

func TestEveryDataRouteNeedsAUser(t *testing.T) {
	f := newFixture(t)
	for _, path := range []string{"/api/items", "/api/jobs", "/media/1", "/thumbs/1", "/api/training/loras", "/api/auth/me"} {
		if res, _ := f.do("GET", path, nil, "Authorization", ""); res.StatusCode != http.StatusUnauthorized {
			t.Errorf("%s: %d", path, res.StatusCode)
		}
	}
	for _, path := range []string{"/api/docs", "/api/openapi.json", "/"} {
		if res, _ := f.do("GET", path, nil, "Authorization", ""); res.StatusCode == http.StatusUnauthorized {
			t.Errorf("%s needs a login", path)
		}
	}
	if res, _ := f.do("GET", "/api/items", nil, "Authorization", "Bearer lab_nope"); res.StatusCode != http.StatusUnauthorized {
		t.Error("unknown key accepted")
	}
}

func TestLoginSessionAndPassword(t *testing.T) {
	f := newFixture(t)
	f.addUser("bob", "old password", false)
	login := func(password string) *http.Response {
		res, _ := f.do("POST", "/api/auth/login", strings.NewReader(`{"name":"BOB","password":"`+password+`"}`),
			"Content-Type", "application/json", "Authorization", "")
		return res
	}
	if res := login("wrong"); res.StatusCode != http.StatusUnauthorized {
		t.Fatal("wrong password:", res.StatusCode)
	}
	res := login("old password")
	cookie := res.Header.Get("Set-Cookie")
	if res.StatusCode != http.StatusOK || !strings.Contains(cookie, "HttpOnly") || !strings.Contains(cookie, "SameSite=Strict") {
		t.Fatal(res.StatusCode, cookie)
	}
	session := strings.Split(cookie, ";")[0]
	if res, body := f.do("GET", "/api/auth/me", nil, "Authorization", "", "Cookie", session); res.StatusCode != 200 || !strings.Contains(string(body), `"bob"`) {
		t.Fatal(res.StatusCode, string(body))
	}
	other := strings.Split(login("old password").Header.Get("Set-Cookie"), ";")[0]
	if res, _ := f.do("PUT", "/api/auth/password", strings.NewReader(`{"current":"old password","new":"new password"}`),
		"Content-Type", "application/json", "Authorization", "", "Cookie", session); res.StatusCode != http.StatusNoContent {
		t.Fatal("password change:", res.StatusCode)
	}
	if res, _ := f.do("GET", "/api/auth/me", nil, "Authorization", "", "Cookie", other); res.StatusCode != http.StatusUnauthorized {
		t.Fatal("other sessions survive a password change")
	}
	f.do("POST", "/api/auth/logout", nil, "Authorization", "", "Cookie", session)
	if res, _ := f.do("GET", "/api/auth/me", nil, "Authorization", "", "Cookie", session); res.StatusCode != http.StatusUnauthorized {
		t.Fatal("session survives logout")
	}
	if login("new password").StatusCode != http.StatusOK {
		t.Fatal("new password does not work")
	}
}

func TestAPIKeys(t *testing.T) {
	f := newFixture(t)
	bob := f.addUser("bob", "password", false)
	code, out := f.as(bob).json("POST", "/api/auth/keys", map[string]any{"name": "my bot"})
	key, _ := out["key"].(string)
	if code != http.StatusCreated || !strings.HasPrefix(key, "lab_") || !strings.HasPrefix(key, out["prefix"].(string)) {
		t.Fatal(code, out)
	}
	if res, _ := f.do("GET", "/api/items", nil, "Authorization", "Bearer "+key); res.StatusCode != 200 {
		t.Fatal("new key:", res.StatusCode)
	}
	_, list := f.as(bob).json("GET", "/api/auth/keys", nil)
	keys := list["keys"].([]any)
	if len(keys) != 2 || keys[1].(map[string]any)["key"] != nil {
		t.Fatal("the list must not show the key:", list)
	}
	id := itoa(int64(out["id"].(float64)))
	if code, _ := f.json("DELETE", "/api/auth/keys/"+id, nil); code != http.StatusNotFound {
		t.Fatal("admin deleted bob's key through their own list:", code)
	}
	if code, _ := f.as(bob).json("DELETE", "/api/auth/keys/"+id, nil); code != http.StatusNoContent {
		t.Fatal(code)
	}
	if res, _ := f.do("GET", "/api/items", nil, "Authorization", "Bearer "+key); res.StatusCode != http.StatusUnauthorized {
		t.Fatal("revoked key works")
	}
}

func TestUserAdministration(t *testing.T) {
	f := newFixture(t)
	bob := f.addUser("bob", "password", false)
	if code, _ := f.as(bob).json("GET", "/api/users", nil); code != http.StatusForbidden {
		t.Fatal("non-admin lists users:", code)
	}
	code, out := f.json("POST", "/api/users", map[string]any{"name": "carol", "password": "carol's password"})
	if code != http.StatusCreated || out["admin"] != false {
		t.Fatal(code, out)
	}
	if code, _ := f.json("POST", "/api/users", map[string]any{"name": "Carol", "password": "another one"}); code != http.StatusConflict {
		t.Fatal("duplicate name:", code)
	}
	for _, bad := range []map[string]any{{"name": "a b", "password": "long enough"}, {"name": "dave", "password": "short"}} {
		if code, _ := f.json("POST", "/api/users", bad); code != http.StatusBadRequest {
			t.Fatal(bad, code)
		}
	}
	if code, _ := f.json("PUT", "/api/users/"+itoa(f.admin.ID), map[string]any{"disabled": true}); code != http.StatusBadRequest {
		t.Fatal("an admin locked themselves out:", code)
	}
	if code, _ := f.json("PUT", "/api/users/"+itoa(bob.ID), map[string]any{"disabled": true}); code != http.StatusNoContent {
		t.Fatal(code)
	}
	if code, _ := f.as(bob).json("GET", "/api/auth/me", nil); code != http.StatusUnauthorized {
		t.Fatal("disabled user still works")
	}
	_, list := f.json("GET", "/api/users", nil)
	if users := list["users"].([]any); len(users) != 3 {
		t.Fatal(list)
	}
}

func TestBehindAnHTTPSProxy(t *testing.T) {
	f := newFixture(t)
	f.addUser("bob", "password", false)
	res, _ := f.do("POST", "/api/auth/login", strings.NewReader(`{"name":"bob","password":"password"}`),
		"Content-Type", "application/json", "Authorization", "", "X-Forwarded-Proto", "https")
	if !strings.Contains(res.Header.Get("Set-Cookie"), "Secure") {
		t.Fatal("the session cookie is not Secure behind HTTPS:", res.Header.Get("Set-Cookie"))
	}
	if _, body := f.do("GET", "/api/docs", nil, "X-Forwarded-Proto", "https"); !strings.Contains(string(body), "https://127.0.0.1") {
		t.Fatal("the guide shows http URLs behind HTTPS")
	}
}
