package api

import (
	"fmt"
	"os"
	"strings"
	"time"
)

// Progress renders one live line for a single file download.
type Progress struct {
	label    string
	total    int64
	done     int64
	last     time.Time
	width    int
	terminal bool
}

func newProgress(model, file string, total int64) *Progress {
	p := &Progress{
		label:    model + "  " + file,
		total:    total,
		last:     time.Now(),
		terminal: isTerminal(os.Stderr),
	}
	if p.terminal {
		p.render()
	} else {
		fmt.Fprintf(os.Stderr, "downloading %s\n", file)
	}
	return p
}

func (p *Progress) Write(b []byte) (int, error) {
	p.done += int64(len(b))
	if p.terminal && time.Since(p.last) >= 100*time.Millisecond {
		p.last = time.Now()
		p.render()
	}
	return len(b), nil
}

func (p *Progress) finish() {
	if p.terminal {
		p.render()
		fmt.Fprintln(os.Stderr)
	} else {
		fmt.Fprintf(os.Stderr, "downloaded %s (%s)\n", p.label,
			humanBytes(p.done))
	}
}

func (p *Progress) render() {
	text := p.label
	if p.total > 0 {
		percent := 100 * float64(p.done) / float64(p.total)
		text += fmt.Sprintf("  %.1f%%  %s / %s", percent, humanBytes(p.done),
			humanBytes(p.total))
	} else {
		text += "  " + humanBytes(p.done)
	}
	padding := ""
	if len(text) < p.width {
		padding = strings.Repeat(" ", p.width-len(text))
	}
	p.width = len(text)
	fmt.Fprintf(os.Stderr, "\r%s%s", text, padding)
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

func humanBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}
