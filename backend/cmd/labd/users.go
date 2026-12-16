package main

import (
	"context"
	"errors"
	"fmt"
	"io"

	"labd/internal/auth"
	"labd/internal/store"
)

const userUsage = "usage: labd user add <name> [admin] | labd user reset <name> | labd user list"

// userCommand manages accounts on the server itself, for the first admin and lost admin passwords.
// New and reset passwords are random and printed once.
func userCommand(st *store.Store, args []string, out io.Writer) error {
	ctx := context.Background()
	switch {
	case len(args) == 1 && args[0] == "list":
		users, err := st.Users(ctx)
		for _, u := range users {
			role := "user"
			if u.Admin {
				role = "admin"
			}
			if u.Disabled {
				role += " (disabled)"
			}
			fmt.Fprintf(out, "%d\t%s\t%s\n", u.ID, u.Name, role)
		}
		return err
	case (len(args) == 2 || len(args) == 3 && args[2] == "admin") && args[0] == "add":
		if !auth.ValidName(args[1]) {
			return errors.New("names need 1 to 40 letters, digits, dots, dashes or underscores")
		}
		password, admin := auth.RandomPassword(), len(args) == 3
		if _, err := st.CreateUser(ctx, args[1], auth.HashPassword(password), admin); err != nil {
			return err
		}
		role := "user"
		if admin {
			role = "admin"
		}
		fmt.Fprintf(out, "made %s %s, password: %s\n", role, args[1], password)
		return nil
	case len(args) == 2 && args[0] == "reset":
		u, _, err := st.UserByName(ctx, args[1])
		if err != nil {
			return fmt.Errorf("%s: %w", args[1], err)
		}
		password := auth.RandomPassword()
		if err := st.UpdateUser(ctx, u.ID, store.UserUpdate{Password: new(auth.HashPassword(password)),
			Disabled: new(false), RevokeKeys: true}); err != nil {
			return err
		}
		fmt.Fprintf(out, "reset %s (enabled, sessions ended, API keys revoked), password: %s\n", u.Name, password)
		return nil
	}
	return errors.New(userUsage)
}
