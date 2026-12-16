package auth

import (
	"strings"
	"testing"
)

func TestPasswords(t *testing.T) {
	Iterations = 1000
	hash := HashPassword("correct horse")
	if !CheckPassword(hash, "correct horse") || CheckPassword(hash, "wrong") {
		t.Fatal("password check is wrong")
	}
	if HashPassword("correct horse") == hash {
		t.Fatal("same salt twice")
	}
	for _, bad := range []string{"", "x", "pbkdf2-sha256$0$AA$AA", strings.Replace(hash, "pbkdf2", "md5", 1)} {
		if CheckPassword(bad, "correct horse") {
			t.Fatalf("%q matched", bad)
		}
	}
}

func TestTokens(t *testing.T) {
	a, hash := NewToken(KeyPrefix)
	b, _ := NewToken(KeyPrefix)
	if a == b || !strings.HasPrefix(a, "lab_") || len(a) != 47 || HashToken(a) != hash || hash == a {
		t.Fatalf("token %q hash %q", a, hash)
	}
}
