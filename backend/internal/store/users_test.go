package store

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestUsersSessionsAndKeys(t *testing.T) {
	s, ctx := open(t), context.Background()
	now := time.UnixMilli(1_000_000)
	s.now = func() time.Time { return now }
	admin, err := s.CreateUser(ctx, "Alex", "hash", true)
	if err != nil || !admin.Admin || admin.Name != "Alex" {
		t.Fatal(admin, err)
	}
	if _, err := s.CreateUser(ctx, "alex", "h", false); !errors.Is(err, ErrExists) {
		t.Fatal("names must be unique ignoring case:", err)
	}
	bob, _ := s.CreateUser(ctx, "bob", "h", false)
	if u, hash, err := s.UserByName(ctx, "ALEX"); err != nil || u.ID != admin.ID || hash != "hash" {
		t.Fatal(u, hash, err)
	}

	s.CreateSession(ctx, bob.ID, "s1", time.Hour)
	s.CreateSession(ctx, bob.ID, "s2", time.Hour)
	if u, err := s.SessionUser(ctx, "s1"); err != nil || u.ID != bob.ID {
		t.Fatal(u, err)
	}
	newHash := "new"
	s.UpdateUser(ctx, bob.ID, UserUpdate{Password: &newHash, KeepSession: "s2"}) // a password change keeps only the current session
	if _, err := s.SessionUser(ctx, "s1"); !errors.Is(err, ErrNotFound) {
		t.Fatal("s1 survived:", err)
	}
	now = now.Add(2 * time.Hour)
	if _, err := s.SessionUser(ctx, "s2"); !errors.Is(err, ErrNotFound) {
		t.Fatal("expired session works:", err)
	}

	key, _ := s.CreateKey(ctx, bob.ID, "bot", "lab_abcdefgh", "k1")
	if u, err := s.KeyUser(ctx, "k1"); err != nil || u.ID != bob.ID {
		t.Fatal(u, err)
	}
	if keys, _ := s.Keys(ctx, bob.ID); len(keys) != 1 || keys[0].LastUsed != now.UnixMilli() || keys[0].Prefix != "lab_abcdefgh" {
		t.Fatal(keys)
	}
	if err := s.DeleteKey(ctx, admin.ID, key.ID); !errors.Is(err, ErrNotFound) {
		t.Fatal("deleted another user's key:", err)
	}
	s.UpdateUser(ctx, bob.ID, UserUpdate{Password: &newHash}) // an own change keeps the keys
	if _, err := s.KeyUser(ctx, "k1"); err != nil {
		t.Fatal(err)
	}
	s.CreateKey(ctx, admin.ID, "admin bot", "lab_admin", "k2")
	s.UpdateUser(ctx, admin.ID, UserUpdate{Password: &newHash, RevokeKeys: true}) // a reset revokes them
	if _, err := s.KeyUser(ctx, "k2"); !errors.Is(err, ErrNotFound) {
		t.Fatal("a reset kept the key:", err)
	}
	disabled := true
	s.UpdateUser(ctx, bob.ID, UserUpdate{Disabled: &disabled})
	if _, err := s.KeyUser(ctx, "k1"); !errors.Is(err, ErrNotFound) {
		t.Fatal("disabled user's key works:", err)
	}
	if users, _ := s.Users(ctx); len(users) != 2 || !users[1].Disabled {
		t.Fatal(users)
	}
}

func TestOwnership(t *testing.T) {
	s, ctx := open(t), context.Background()
	old := addItem(t, s, Item{Origin: OriginUpload}) // from before accounts existed
	oldJob, _ := s.AddJob(ctx, Job{Kind: "k", Worker: "w", Params: []byte(`{}`), State: "done"}, nil)
	first, _ := s.CreateUser(ctx, "first", "h", true)
	bob, _ := s.CreateUser(ctx, "bob", "h", false)
	if item, _ := s.Item(ctx, old.ID); item.Owner != first.ID {
		t.Fatal("the first user does not own old items:", item.Owner)
	}
	if job, _ := s.Job(ctx, oldJob); job.Owner != first.ID {
		t.Fatal("the first user does not own old jobs:", job.Owner)
	}
	bobJob, _ := s.AddJob(ctx, Job{Kind: "k", Worker: "w", Params: []byte(`{}`), State: "queued", Owner: bob.ID}, nil)
	result := addItem(t, s, Item{JobID: &bobJob}) // a worker result belongs to the job's owner
	if result.Owner != bob.ID {
		t.Fatal("result owner:", result.Owner)
	}
	if items, _, _ := s.Items(ctx, Filter{Owner: bob.ID}); len(items) != 1 || items[0].ID != result.ID {
		t.Fatal(items)
	}
	if jobs, _ := s.Jobs(ctx, first.ID, 50); len(jobs) != 2 { // own history and every active job
		t.Fatal(jobs)
	}
	if jobs, _ := s.Jobs(ctx, bob.ID, 50); len(jobs) != 1 {
		t.Fatal("bob sees first's finished job:", jobs)
	}
	if copies, _ := s.RetryAll(ctx, []int64{oldJob}); len(copies) != 1 {
		t.Fatal(copies)
	} else if job, _ := s.Job(ctx, copies[0]); job.Owner != first.ID {
		t.Fatal("a retry changes the owner")
	}
	s.Transition(ctx, bobJob, []string{"queued"}, "done", JobUpdate{})
	if pruned, _ := s.Prune(ctx, first.ID, result.ID); len(pruned) != 0 {
		t.Fatal("first pruned bob's results:", pruned)
	}
}
