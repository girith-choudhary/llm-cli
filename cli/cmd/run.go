package cmd

import (
	"fmt"
	"os"
	"path/filepath"

	"llmcli/api"
	"llmcli/runner"
)

type modelSpec struct {
	Arch string // engine folder: engine/models/<arch>
	Name string // weights folder: models/<name>
	Repo string // huggingface repo
}

var models = map[string]modelSpec{
	"glm-ocr": {Arch: "glm-ocr", Name: "GLM-OCR", Repo: "zai-org/GLM-OCR"},
	"glimmer-1.5": {
		Arch: "glimmer-1.5",
		Name: "Muse-Glimmer-1.5-30B-INT4",
		Repo: "meta-models/Muse-Glimmer-1.5-30B-INT4",
	},
}

// Run resolves a model, makes sure its weights are on disk (downloading them
// if needed), then hands the model directory to the engine.
func Run(args []string) error {
	if len(args) != 1 {
		return fmt.Errorf("usage: llm-cli run <model>")
	}
	spec, ok := models[args[0]]
	if !ok {
		return fmt.Errorf("unknown model %q", args[0])
	}

	root, err := runner.Root()
	if err != nil {
		return err
	}
	dir := filepath.Join(root, "models", spec.Name)
	if !runner.HasWeights(dir) {
		if err := download(spec, dir); err != nil {
			return err
		}
	}

	engine, err := runner.Engine(spec.Arch)
	if err != nil {
		return err
	}
	return runner.Exec(engine, []string{dir})
}

func download(spec modelSpec, dir string) error {
	token := os.Getenv("HF_TOKEN")
	if token == "" {
		token = os.Getenv("HUGGING_FACE_HUB_TOKEN")
	}
	files, err := api.ListFiles(spec.Repo, token)
	if err != nil {
		return err
	}
	fmt.Println()
	for _, file := range files {
		if !api.Needed(file) {
			continue
		}
		if err := api.Download(spec.Repo, file, filepath.Join(dir, file), token, spec.Name); err != nil {
			return err
		}
	}
	fmt.Printf("\n%s downloaded\n", spec.Name)
	return nil
}
