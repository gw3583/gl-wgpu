use std::path::PathBuf;

use shader_cases::specialize::program_sources;
use shader_cases::{collect_test_files, parse_file, Expectation, Summary};

fn shaders_dir(api: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join(api)
        .join("shaders")
}

fn parse_dir(api: &str) -> Summary {
    let dir = shaders_dir(api);
    let files = collect_test_files(std::slice::from_ref(&dir)).unwrap();
    assert!(!files.is_empty(), "no .test files in {}", dir.display());
    let mut total = Summary::default();
    let mut errors = Vec::new();
    for path in &files {
        match parse_file(path) {
            Ok(file) => {
                for (_, case) in file.cases() {
                    for (name, kind) in case.instances() {
                        let p = program_sources(case, kind);
                        assert!(
                            !p.vertex.contains("${") && !p.fragment.contains("${"),
                            "{}: unexpanded template in {}",
                            path.display(),
                            name
                        );
                    }
                }
                total.add(&Summary::of(&file));
            }
            Err(e) => errors.push(e.to_string()),
        }
    }
    assert!(errors.is_empty(), "parse errors:\n{}", errors.join("\n"));
    total
}

#[test]
fn gles2_shaders_parse() {
    let s = parse_dir("gles2");
    assert_eq!((s.groups, s.cases, s.instances), (77, 1890, 3695));
    assert_eq!(s.expectation_count(Expectation::Pass), 1463);
    assert_eq!(s.expectation_count(Expectation::CompileFail), 415);
    assert_eq!(s.expectation_count(Expectation::LinkFail), 10);
    assert_eq!(s.expectation_count(Expectation::BuildSuccessful), 2);
}

#[test]
fn gles3_shaders_parse() {
    let s = parse_dir("gles3");
    assert_eq!((s.groups, s.cases, s.instances), (96, 2941, 5694));
    assert_eq!(s.expectation_count(Expectation::Pass), 2190);
    assert_eq!(s.expectation_count(Expectation::CompileFail), 721);
    assert_eq!(s.expectation_count(Expectation::LinkFail), 24);
    assert_eq!(s.expectation_count(Expectation::CompileOrLinkFail), 2);
    assert_eq!(s.expectation_count(Expectation::BuildSuccessful), 4);
}
