package kinds

import "testing"

func TestLoRAOutputIsNotAnOrdinaryInput(t *testing.T) {
	raw := []byte(`{"worker":"moss-train","kinds":[{"id":"moss.train","output":"lora","params":{"type":"object"},"inputs":[]}]}`)
	r, err := Load(map[string][]byte{"moss-train": raw})
	if err != nil {
		t.Fatal(err)
	}
	k, _ := r.Kind("moss.train")
	if k.Output != "lora" {
		t.Fatalf("kind %+v", k)
	}
	if err := r.Replace("other", []byte(`{"worker":"other","kinds":[{"id":"bad","output":"image","params":{"type":"object"},"inputs":[{"field":"lora","media":["lora"],"min":0,"max":1}]}]}`)); err == nil {
		t.Fatal("LoRA accepted as ordinary media input")
	}
}
