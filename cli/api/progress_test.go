package api

import (
	"io"
	"os"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestFitLineStaysWithinWidth(t *testing.T) {
	label := "Muse-Glimmer-1.5-30B-INT4  model-00001-of-00004.safetensors"
	stats := "  5.5%  282.3 MiB / 5.0 GiB"
	for _, cols := range []int{20, 40, 60, 80, 120} {
		line := fitLine(label, stats, cols)
		if got := utf8.RuneCountInString(line); got > cols-1 {
			t.Errorf("cols=%d: line is %d runes, want <= %d: %q", cols, got, cols-1, line)
		}
		if strings.ContainsAny(line, "\r\n") {
			t.Errorf("cols=%d: line contains a control character: %q", cols, line)
		}
	}
}

func TestFitLineKeepsStatsWhenPossible(t *testing.T) {
	line := fitLine("Muse-Glimmer-1.5-30B-INT4  model-00001-of-00004.safetensors",
		"  5.5%  282.3 MiB / 5.0 GiB", 60)
	if !strings.HasSuffix(line, "  5.5%  282.3 MiB / 5.0 GiB") {
		t.Errorf("stats were lost: %q", line)
	}
	if !strings.Contains(line, "...") {
		t.Errorf("label was not shortened with an ellipsis: %q", line)
	}
}

func TestRenderClearsLineAndDoesNotWrap(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stderr
	os.Stderr = w
	defer func() { os.Stderr = old }()

	p := &Progress{
		label:    "Muse-Glimmer-1.5-30B-INT4  model-00001-of-00004.safetensors",
		total:    5000000000,
		done:     282300000,
		cols:     60,
		terminal: true,
	}
	p.render()
	w.Close()
	os.Stderr = old

	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	if !strings.HasPrefix(s, "\r\x1b[2K") {
		t.Errorf("render did not clear the line: %q", s)
	}
	line := strings.TrimPrefix(s, "\r\x1b[2K")
	if strings.ContainsAny(line, "\r\n") {
		t.Errorf("render output contains a newline or carriage return: %q", s)
	}
	if got := utf8.RuneCountInString(line); got > 59 {
		t.Errorf("render output is %d runes, want <= 59: %q", got, line)
	}
}
