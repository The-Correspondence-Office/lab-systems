// Package auth hashes passwords and makes session tokens and API keys.
package auth

import (
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// Iterations is the OWASP 2023 PBKDF2-SHA256 figure. Tests lower it.
var Iterations = 600_000

const KeyPrefix = "lab_"

var b64 = base64.RawURLEncoding

var userName = regexp.MustCompile(`^[A-Za-z0-9._-]{1,40}$`)

// ValidName reports whether name is 1 to 40 letters, digits, dots, dashes or underscores.
func ValidName(name string) bool { return userName.MatchString(name) }

// RandomPassword is a password for a new or reset account, to be changed by its user.
func RandomPassword() string {
	raw := make([]byte, 15)
	rand.Read(raw)
	return b64.EncodeToString(raw)
}

// HashPassword returns "pbkdf2-sha256$<iterations>$<salt>$<hash>".
func HashPassword(password string) string {
	salt := make([]byte, 16)
	rand.Read(salt)
	return encode(Iterations, salt, derive(password, salt, Iterations))
}

func derive(password string, salt []byte, iterations int) []byte {
	key, err := pbkdf2.Key(sha256.New, password, salt, iterations, 32)
	if err != nil {
		panic(err) // only for out-of-range parameters, which are constants here
	}
	return key
}

func encode(iterations int, salt, hash []byte) string {
	return fmt.Sprintf("pbkdf2-sha256$%d$%s$%s", iterations, b64.EncodeToString(salt), b64.EncodeToString(hash))
}

// CheckPassword reports whether password matches encoded. A malformed encoding never matches.
func CheckPassword(encoded, password string) bool {
	parts := strings.Split(encoded, "$")
	if len(parts) != 4 || parts[0] != "pbkdf2-sha256" {
		return false
	}
	iterations, err := strconv.Atoi(parts[1])
	salt, err1 := b64.DecodeString(parts[2])
	want, err2 := b64.DecodeString(parts[3])
	if err != nil || err1 != nil || err2 != nil || iterations < 1 || iterations > 10_000_000 || len(want) != 32 {
		return false
	}
	return subtle.ConstantTimeCompare(derive(password, salt, iterations), want) == 1
}

// Waste spends the time of one password check, so a login takes as long whether or not the name exists.
func Waste(password string) {
	CheckPassword(encode(Iterations, make([]byte, 16), make([]byte, 32)), password)
}

// NewToken returns a random token with prefix and the hash to store for it.
func NewToken(prefix string) (token, hash string) {
	raw := make([]byte, 32)
	rand.Read(raw)
	token = prefix + b64.EncodeToString(raw)
	return token, HashToken(token)
}

// KeyHint is the start of an API key that the key list shows to recognize it.
func KeyHint(key string) string { return key[:12] }

// HashToken is the stored form of a token: tokens are random, so plain SHA-256 is enough.
func HashToken(token string) string {
	sum := sha256.Sum256([]byte(token))
	return hex.EncodeToString(sum[:])
}
