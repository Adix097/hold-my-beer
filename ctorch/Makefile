CC = gcc
CFLAGS = -std=c11 -Wall -Wextra -Wpedantic -g -O0 -fsanitize=address,undefined -Iinclude
SRC = $(shell find src -type f -name '*.c' | sort)
HEADERS = $(shell find include -type f -name '*.h' | sort)
TESTS = $(patsubst tests/%.c,build/%, $(wildcard tests/*.c))
TEST ?=
RUN_TESTS = $(if $(TEST),build/$(TEST),$(TESTS))

build/%: tests/%.c $(SRC) $(HEADERS)
	@mkdir -p build
	$(CC) $(CFLAGS) $(SRC) $< -o $@ -lm

test: $(RUN_TESTS)
	@for t in $(RUN_TESTS); do \
		echo "== $$t =="; \
		$$t || exit 1; \
	done

EXAMPLES = $(patsubst examples/%.c,build/examples/%,$(wildcard examples/*.c))

build/examples/%: examples/%.c $(SRC) $(HEADERS)
	@mkdir -p build/examples
	$(CC) $(CFLAGS) $(SRC) $< -o $@ -lm

example: build/examples/$(EXAMPLE)
	./build/examples/$(EXAMPLE)

examples: $(EXAMPLES)
	@for e in $(EXAMPLES); do echo "== $$e =="; ./$$e || exit 1; done

clean:
	rm -rf build

.PHONY: test clean example examples