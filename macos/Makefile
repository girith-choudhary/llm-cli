.PHONY: app run test clean

app:
	./Scripts/build-app.sh

run: app
	open build/LLM.app

test:
	swift test

clean:
	swift package clean
	rm -rf build
