package main

import (
	"fmt"
	"os"

	"llmcli/cmd"
)

func usage() {
	fmt.Fprintln(os.Stderr, "usage: llm-cli run <model>")
	fmt.Fprintln(os.Stderr, "models: glm-ocr, glimmer-1.5")
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}

	var err error
	switch os.Args[1] {
	case "run":
		err = cmd.Run(os.Args[2:])
	default:
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
