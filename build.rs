//! Build script: with the `gguf` feature, compile the C++ shim in
//! `src/llama_chat.cpp` against the llama.cpp that `llama-cpp-sys-2` builds.
//!
//! The shim reaches llama.cpp's `common` chat code (chat templates, tool-call
//! grammars, the response parser), which `llama-cpp-2` no longer wraps. It
//! must see the very headers that `common` was compiled from, so the include
//! paths come from llama-cpp-sys-2's own CMake build rather than a guess.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "gguf")]
    gguf::build_chat_shim();
}

#[cfg(feature = "gguf")]
mod gguf {
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};

    const SHIM: &str = "src/llama_chat.cpp";

    pub fn build_chat_shim() {
        println!("cargo:rerun-if-changed={SHIM}");
        let llama_src = llama_cpp_source_dir();

        let mut build = cc::Build::new();
        build
            .cpp(true)
            .file(SHIM)
            .include(&llama_src)
            .include(llama_src.join("common"))
            .include(llama_src.join("include"))
            .include(llama_src.join("ggml/include"))
            .include(llama_src.join("vendor"))
            // llama.cpp's common library is always built as Release (or
            // RelWithDebInfo); match it so inline code agrees on asserts
            .define("NDEBUG", None)
            .flag_if_supported("-std=c++17")
            .pic(true)
            .warnings(false);

        let target = env::var("TARGET").unwrap_or_default();
        if target.contains("msvc") {
            build.flag("/std:c++17").flag("/EHsc").flag("/utf-8");
        }
        // llama-cpp-sys-2 already links the C++ standard library on Apple;
        // a second -lc++ from cc is redundant there.
        if target.contains("apple") {
            build.cpp_link_stdlib(None);
        }

        build.compile("island_llama_chat");
    }

    /// The llama.cpp source tree llama-cpp-sys-2 compiled.
    ///
    /// llama-cpp-sys-2 (`links = "llama"`) exports `DEP_LLAMA_GGML_CMAKE_DIR`,
    /// `<its OUT_DIR>/lib/cmake`. Its CMake build directory next to that records
    /// the source tree in `CMakeCache.txt`. `ISLAND_LLAMA_CPP_DIR` overrides it.
    fn llama_cpp_source_dir() -> PathBuf {
        println!("cargo:rerun-if-env-changed=ISLAND_LLAMA_CPP_DIR");
        if let Ok(dir) = env::var("ISLAND_LLAMA_CPP_DIR") {
            return check_source_dir(PathBuf::from(dir));
        }

        let cmake_dir = env::var("DEP_LLAMA_GGML_CMAKE_DIR").unwrap_or_else(|_| {
            panic!(
                "llama-cpp-sys-2 did not export DEP_LLAMA_GGML_CMAKE_DIR; \
                 set ISLAND_LLAMA_CPP_DIR to its llama.cpp source directory"
            )
        });
        // <OUT_DIR>/lib/cmake or <OUT_DIR>/lib64/cmake
        let sys_out_dir = Path::new(&cmake_dir)
            .ancestors()
            .nth(2)
            .expect("DEP_LLAMA_GGML_CMAKE_DIR has an OUT_DIR")
            .to_path_buf();
        let cache = sys_out_dir.join("build").join("CMakeCache.txt");
        let text = fs::read_to_string(&cache).unwrap_or_else(|e| {
            panic!(
                "cannot read {}: {e}; set ISLAND_LLAMA_CPP_DIR to the llama.cpp source directory",
                cache.display()
            )
        });
        let source = text
            .lines()
            .find_map(|line| line.strip_prefix("CMAKE_HOME_DIRECTORY:INTERNAL="))
            .unwrap_or_else(|| {
                panic!(
                    "no CMAKE_HOME_DIRECTORY in {}; set ISLAND_LLAMA_CPP_DIR to the llama.cpp source directory",
                    cache.display()
                )
            });
        check_source_dir(PathBuf::from(source.trim()))
    }

    fn check_source_dir(dir: PathBuf) -> PathBuf {
        let header = dir.join("common").join("chat.h");
        assert!(
            header.is_file(),
            "{} not found: llama-cpp-sys-2 must be built with its `common` feature",
            header.display()
        );
        dir
    }
}
