package library

import "testing"

func TestOpenInitializesTraining(t *testing.T) {
	lib := newLibrary(t)
	if lib.Training == nil {
		t.Fatal("missing training store")
	}
	if _, err := lib.Training.Create("owned dataset", 0); err != nil {
		t.Fatal(err)
	}
}
