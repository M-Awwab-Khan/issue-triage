# NER annotation guide (gold set, Phase 3.6)

The text is the issue title, a blank line, then the original body. Label every mention, anywhere in
the text (title, prose, code blocks, template fields). Spans never overlap. Use the shortest span
that is the entity, with no surrounding punctuation or quotes. When unsure whether something is an
entity, leave it out: the set measures precision as well as recall.

| Label | What to mark | Examples | Do not mark |
|---|---|---|---|
| VERSION | A Godot engine version, including channel/build: the version the issue is about, was tested on, or compares against | `4.2.1`, `v3.5.2.stable.official`, `4.3 beta 2`, `3.x`, `master`, `4.0-dev` | other software versions (Python, Android, gradle, Visual Studio), a bare number that is not a version (`4.2 seconds`), commit hashes alone |
| OS | An operating system name, with its version or distribution if given in the same phrase | `Windows 10`, `Ubuntu 22.04`, `macOS 14.2`, `Arch Linux`, `Android 13`, `iOS`, `Linux` | the abbreviation "OS" itself, shells, "desktop", device models |
| RENDERER | A graphics API or Godot rendering method | `Vulkan`, `OpenGL ES 3.0`, `GLES2`, `Compatibility`, `Forward+`, `Mobile`, `Metal`, `D3D12` | "graphics", "shader", "renderer" as a word |
| GPU | A graphics card or integrated GPU name | `NVIDIA GeForce GTX 1060`, `Intel(R) UHD Graphics 620`, `AMD Radeon RX 6700 XT`, `Mali-G76` | the driver version, the vendor alone in prose ("nvidia drivers"), CPUs |
| ERROR_MESSAGE | The whole line the engine or editor printed as an error | `ERROR: Cannot open file 'res://x.tscn'.`, `SCRIPT ERROR: Parse Error: ...`, `USER ERROR: ...` | the stack-trace lines under it, warnings (`WARNING:`), the reporter's own sentences about the error |
| COMPONENT | A Godot class name | `Node2D`, `CharacterBody3D`, `RigidBody2D`, `TileMap`, `AnimationPlayer`, `GDScript` (as a class) | method, property, signal and enum names (`move_and_slide`), node names the user chose, a common word that happens to equal a class (`node`, `image`, `control` as plain words; the capitalised class name in code or a node-type phrase is marked) |

Details
- A system line such as `Godot Engine v4.2.1.stable.official - Windows 10 - Vulkan (Forward+) - NVIDIA GeForce GTX 1060 - Intel(R) Core(TM) i7`: mark the version, OS, `Vulkan` and `Forward+` as RENDERER (two spans), and the GPU; the CPU is not an entity.
- `Vulkan (Forward+)`: two RENDERER spans, `Vulkan` and `Forward+`.
- An ERROR_MESSAGE span is the whole line from `ERROR:` to the end of the line. A class name inside it stays part of the error span (no nested spans).
- Mentions of a version in a comparison ("worked in 3.5, broken in 4.2") are both VERSION.
- Markdown formatting characters (`**`, backticks, `#`) are not part of a span.
- Template headings (`### Godot version`) are not entities; the text under them is.

This guide was written before any issue was annotated; changes made after the pilot are listed in
docs/decisions.md.

## Rulings added after the pilot (10 issues, before the other 190 were annotated)
- Engine error lines without an `ERROR:` prefix, such as `scene/gui/text_edit.cpp:3581 - Index p_from_line = -1 is out of bounds`: mark the whole printed line as ERROR_MESSAGE (a source file, line number and message printed by the engine). Stack-trace frames and the reporter's own sentences stay unmarked.
- `GDScript` is marked only when it names the class or resource type (`GDScript` resource, `extends GDScript`), not when it names the language ("in GDScript", "GDScript proposal").
- Mark COMPONENT only for classes in the official class reference. Internal editor classes that are not in the reference (for example `TextureRegionEditorPlugin`) and node names the user chose are not marked. A capitalised word that is also a plain word (`Environment`, `Image`, `Control`) is marked when the text clearly means the class (code, a node or resource type phrase), not in plain prose.
- `master` / `Master` meaning the engine's development branch is a VERSION.
- When one full version string contains another (`v4.2.1.rc1` and `v4.2.1.rc1.official`), each full string is its own span; do not nest.
- Ruling added after annotation, when batches were found to treat these differently: built-in value types (`Vector2`, `Vector3`, `Vector2i`, `Rect2`, `Color`, `Transform2D`, `Transform3D`, `Basis`, `Quaternion`, `AABB`, `Plane`, `String`, `Array`, `Dictionary`, `Object`, `Variant`) are NOT COMPONENT. Two of five batches had left them out and two had marked them, so `scripts/phase3/ner_gold_assemble.py` removes them from every batch (the annotators' original files are unchanged).
