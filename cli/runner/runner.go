package runner

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Root is the project root: $LLM_HOME, the current directory when it looks
// like the repo, or the parent of the directory holding the binary.
func Root() (string, error) {
	if root := os.Getenv("LLM_HOME"); root != "" {
		return root, nil
	}
	if wd, err := os.Getwd(); err == nil && hasEngine(wd) {
		return wd, nil
	}
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	dir := filepath.Dir(exe)
	if filepath.Base(dir) == "bin" {
		return filepath.Dir(dir), nil
	}
	return dir, nil
}

func hasEngine(dir string) bool {
	_, err := os.Stat(filepath.Join(dir, "engine"))
	return err == nil
}

// HasWeights reports whether dir holds at least one safetensors shard.
func HasWeights(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".safetensors") {
			return true
		}
	}
	return false
}

// Engine locates the inference binary for an architecture.
func Engine(arch string) (string, error) {
	if path := os.Getenv("LLM_ENGINE"); path != "" {
		return path, nil
	}
	root, err := Root()
	if err != nil {
		return "", err
	}
	path := filepath.Join(root, "engine", "build", "models", arch, "llm-engine")
	if _, err := os.Stat(path); err != nil {
		return "", fmt.Errorf("engine not found at %s (run make engine)", path)
	}
	return path, nil
}

// Exec runs the engine with the terminal attached.
func Exec(path string, args []string) error {
	cmd := exec.Command(path, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}
