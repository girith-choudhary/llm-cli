package api

import (
	"fmt"
	"os"
	"syscall"
	"time"
	"unicode/utf8"
	"unsafe"
)

// Progress renders one live line for a single file download.
type Progress struct {
	label    string
	total    int64
	done     int64
	last     time.Time
	cols     int
	terminal bool
}

func newProgress(model, file string, total int64) *Progress {
	p := &Progress{
		label:    model + "  " + file,
		total:    total,
		last:     time.Now(),
		cols:     terminalWidth(os.Stderr),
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
	stats := ""
	if p.total > 0 {
		percent := 100 * float64(p.done) / float64(p.total)
		stats = fmt.Sprintf("  %.1f%%  %s / %s", percent, humanBytes(p.done),
			humanBytes(p.total))
	} else {
		stats = "  " + humanBytes(p.done)
	}
	// Keep the whole line strictly shorter than the terminal width. A line that
	// reaches the last column wraps, and then the next carriage return redraws
	// on the wrapped row, leaving the previous frame behind on screen.
	text := fitLine(p.label, stats, p.cols)
	// \r returns to column 0 and \x1b[2K erases the whole line so a shorter frame
	// never leaves remnants of a longer one.
	fmt.Fprintf(os.Stderr, "\r\x1b[2K%s", text)
}

// fitLine joins label and stats so the result fits within cols columns.
// The stats are preserved and the label is shortened with an ellipsis first.
func fitLine(label, stats string, cols int) string {
	max := cols - 1
	if max < 1 {
		max = 79
	}
	if utf8.RuneCountInString(label)+utf8.RuneCountInString(stats) <= max {
		return label + stats
	}
	avail := max - utf8.RuneCountInString(stats)
	if avail < 1 {
		return truncate(stats, max)
	}
	return truncate(label, avail) + stats
}

func truncate(s string, n int) string {
	if n <= 0 {
		return ""
	}
	runes := []rune(s)
	if len(runes) <= n {
		return s
	}
	if n <= 3 {
		return string(runes[:n])
	}
	return string(runes[:n-3]) + "..."
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

// terminalWidth returns the column count of the terminal attached to f, or 80
// when it cannot be determined.
func terminalWidth(f *os.File) int {
	const defaultWidth = 80
	type winsize struct {
		row    uint16
		col    uint16
		xpixel uint16
		ypixel uint16
	}
	ws := winsize{}
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(),
		uintptr(syscall.TIOCGWINSZ), uintptr(unsafe.Pointer(&ws)))
	if errno != 0 || ws.col == 0 {
		return defaultWidth
	}
	return int(ws.col)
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
