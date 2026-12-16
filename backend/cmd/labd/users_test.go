package main

import (
	"bytes"
	"context"
	"path/filepath"
	"strings"
	"testing"

	"labd/internal/auth"
	"labd/internal/store"
)

func TestUserCommand(t *testing.T) {
	auth.Iterations = 1000
	st, err := store.Open(filepath.Join(t.TempDir(), "lab.sqlite3"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	var out bytes.Buffer
	if err := userCommand(st, []string{"add", "alex", "admin"}, &out); err != nil {
		t.Fatal(err)
	}
	password := strings.TrimSpace(strings.TrimPrefix(out.String(), "made admin alex, password: "))
	u, hash, _ := st.UserByName(context.Background(), "alex")
	if !u.Admin || len(password) < 16 || !auth.CheckPassword(hash, password) {
		t.Fatalf("%q %+v", out.String(), u)
	}
	out.Reset()
	userCommand(st, []string{"reset", "alex"}, &out)
	_, hash, _ = st.UserByName(context.Background(), "alex")
	if auth.CheckPassword(hash, password) {
		t.Fatal("reset kept the old password")
	}
	out.Reset()
	userCommand(st, []string{"list"}, &out)
	if !strings.Contains(out.String(), "alex") || !strings.Contains(out.String(), "admin") {
		t.Fatal(out.String())
	}
	if userCommand(st, []string{"add", "bad name"}, &out) == nil {
		t.Fatal("bad name accepted")
	}
}
