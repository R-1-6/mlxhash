SDK=$(shell xcrun --sdk macosx --show-sdk-path)
CXX=$(shell xcrun --sdk macosx -f clang++)

BUILDDIR=build
HOST=$(BUILDDIR)/metalbench

all: $(HOST)

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(HOST): bench_main.mm sha256.metal | $(BUILDDIR)
	$(CXX) -std=c++17 -fobjc-arc -isysroot $(SDK) -framework Metal -framework Foundation -framework QuartzCore bench_main.mm -o $(HOST)

clean:
	rm -rf $(BUILDDIR)

.PHONY: all clean
