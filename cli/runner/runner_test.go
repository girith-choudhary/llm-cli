package runner

import (
	"os"
	"path/filepath"
	"testing"
)

func TestHasWeights(t *testing.T) {
	dir := t.TempDir()
	if HasWeights(dir) {
		t.Fatal("empty dir reported weights")
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !HasWeights(dir) {
		t.Fatal("safetensors shard not detected")
	}
}

func TestRootPrefersLLMHome(t *testing.T) {
	t.Setenv("LLM_HOME", "/tmp/llm-home")
	root, err := Root()
	if err != nil {
		t.Fatal(err)
	}
	if root != "/tmp/llm-home" {
		t.Fatalf("root = %q", root)
	}
}
