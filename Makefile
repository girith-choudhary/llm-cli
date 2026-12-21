.PHONY: all engine cli test clean

all: engine cli

engine:
	$(MAKE) -C engine

cli:
	mkdir -p bin
	cd cli && go build -o ../bin/llm-cli .

test:
	$(MAKE) -C engine test
	cd cli && go test ./...

clean:
	$(MAKE) -C engine clean
	rm -rf bin
