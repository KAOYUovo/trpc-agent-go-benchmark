package dataset

import "testing"

func TestLoCoMoCategories(t *testing.T) {
	for i, want := range []string{"multi-hop", "temporal", "open-domain", "single-hop", "adversarial"} {
		if got := mapCategory(i + 1); got != want {
			t.Errorf("LoCoMo %d = %s, want %s", i+1, got, want)
		}
	}
}
