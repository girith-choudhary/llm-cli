package api

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

const endpoint = "https://huggingface.co"

// Needed reports whether a repo file is part of a runnable checkpoint.
func Needed(name string) bool {
	if strings.HasSuffix(name, ".safetensors") ||
		strings.HasSuffix(name, ".safetensors.index.json") {
		return true
	}
	switch name {
	case "config.json", "preprocessor_config.json", "tokenizer.json",
		"tokenizer_config.json", "generation_config.json", "chat_template.json",
		"chat_template.jinja", "processor_config.json",
		"packed_quant_config.json", "qat_quantization_spec.json":
		return true
	}
	return false
}

// ListFiles returns every filename in a Hugging Face repo.
func ListFiles(repo, token string) ([]string, error) {
	req, err := http.NewRequest(http.MethodGet, endpoint+"/api/models/"+repo, nil)
	if err != nil {
		return nil, err
	}
	setAuth(req, token)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("list %s: %s", repo, resp.Status)
	}
	var info struct {
		Siblings []struct {
			Filename string `json:"rfilename"`
		} `json:"siblings"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		return nil, err
	}
	files := make([]string, 0, len(info.Siblings))
	for _, sibling := range info.Siblings {
		files = append(files, sibling.Filename)
	}
	return files, nil
}

// Download fetches one repo file into dest.
func Download(repo, file, dest, token, model string) error {
	url := endpoint + "/" + repo + "/resolve/main/" + file
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	setAuth(req, token)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download %s: %s", file, resp.Status)
	}
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return err
	}
	tmp := dest + ".part"
	out, err := os.Create(tmp)
	if err != nil {
		return err
	}
	bar := newProgress(model, file, resp.ContentLength)
	if _, err := io.Copy(io.MultiWriter(out, bar), resp.Body); err != nil {
		out.Close()
		os.Remove(tmp)
		return err
	}
	bar.finish()
	if err := out.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dest)
}

func setAuth(req *http.Request, token string) {
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
}
