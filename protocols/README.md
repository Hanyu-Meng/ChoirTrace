# YouChorale validation protocol

The external validation sample is the 40 recordings of 24 works in [PawCT available-audio-434 composition-disjoint v1](https://github.com/Multimodal-Music-Research-Lab/Paw_Choral_AMT/tree/978ddc0b85bab2848fec9144212141783ff79c7f/repro/splits/youchorale_available_audio_434_composition_disjoint_v1). This is a secondary split of [YouChorale by Huiran Yu and Zhiyao Duan](https://github.com/ella-granger/YouChorale). Scores here should be labelled as **external validation**. Historical official-split test scores use different recordings and selection protocols.

## Files

- `valid.json` preserves exact upstream recording IDs and order. Its SHA-256 is `32913ce955b3826c85372cffd31f1be8d94aaf0877d5a53a66d6034ca7e9bbfb`.
- `external.csv` is for repertoire exclusion only. It lists normalized public title and composer, recording ID and split. It uses the 40 validation and 39 reserved recording IDs across 49 works. SHA-256 is `4b99ad4d3eb2a3de1e180316bff0ad3df0a37703f3ad38ed644b49f1b2fbb1bd`. A title match can conflate settings of the same text. Alternate titles, arrangements or missing metadata may evade detection. The original IDs are case-sensitive YouTube IDs.
- To reconstruct this CSV, use upstream `group_map.json` with SHA-256 `d447c0d4bc7a9d722a1e67a5f67e45f622a3b1c995f866fbb957464423882d7c`. Iterate its groups in file order. Keep groups whose split is valid or test. For each recording ID emit normalized_title, normalized_composer, recording ID and split as UTF-8 CSV with LF line endings and the header `title,composer,source_id,split`. The upstream grouping applies Unicode NFKC, case folding, punctuation replacement and whitespace normalization.
- No audio, note data or predictions are bundled. The validation loader reads only the validation manifest. No reserved recording is used for fitting, threshold selection or validation.

## Local input contract

Run `python -B youchorale.py "$ROOT"` before evaluation. It checks coverage and verifies the [audited raw validation count](https://github.com/Multimodal-Music-Research-Lab/Paw_Choral_AMT/tree/978ddc0b85bab2848fec9144212141783ff79c7f/repro/audits/youchorale_composition_disjoint_targets_20260908_bde12f6) of 28,002 notes. It also reports censored boundaries and the canonical count after the following projection.

For each ID, provide one audio file under `audio/` and one annotation under `note/`. Keep the filename stem exact. Audio can be WAV, MP3, FLAC or M4A. Annotations are JSON or the local restricted pickle format with a list of measure dictionaries. Each part maps to rows containing MIDI pitch at column 0 and onset and offset seconds at columns 3 and 4. The adapter reads only recognized data opcodes and numeric scalars via pickletools and struct. Unsupported objects are rejected. It never calls a pickle loader. The original, aligned PawCT note annotations are required for this comparison.

`youchorale.load_valid(root)` yields recording ID, Path to audio, and a list of tuples with voice, MIDI pitch, onset seconds and offset seconds. The default uses ffprobe to read first-stream duration. For exact decoded boundaries pass a callable `duration_fn(path)` that returns decoded samples divided by sample rate. Record the duration method with results since container durations can differ from decoded waveforms.

The [PawCT reference convention](https://github.com/Multimodal-Music-Research-Lab/Paw_Choral_AMT/blob/978ddc0b85bab2848fec9144212141783ff79c7f/docs/DATA.md) retains MIDI 21–108, requires finite positive intervals and maps divisi to S, A, T or B. Attacks outside the recording are dropped. Audible notes with late releases are clipped to the audio duration. Same-family notes at the same pitch with identical nearest 100 Hz attack frames collapse to earliest onset and latest release. Cross-family unisons and rearticulations on separate frames survive. The reference grid is independent of the scoring tolerance.
