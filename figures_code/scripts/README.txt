Rebuild from the exact verified R3 input, not another PREP-D archive.
Extract NCHU_5090_A01_PREP-D-R3_INPUT.zip into a working folder.
Verify MANIFEST_SHA256.txt before running. In a separate scratch folder create a directory named data containing a byte-identical copy of the input source_data directory (or a directory symlink named data). Do not modify source_data. Use:
python build.py --input <scratch-folder> --output <new-output-folder>
python trace_check.py --input <scratch-folder> --output <new-output-folder>
The accepted trace checker expects trace paths data/..., hence the alias.
The output folder must be separate from the accepted input. No PC or signal access is needed. The build reads only aggregate tables.
For the layout test, change to layout_test/ and execute pdflatex -interaction=nonstopmode -halt-on-error layout_test.tex
Optional redrawn-table test: pdflatex -interaction=nonstopmode -halt-on-error layout_redrawn_tables.tex
The output includes class files supplied in input. No alternate class.
