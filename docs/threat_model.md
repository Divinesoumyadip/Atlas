# Threats

| Threat | What limits it | What is left |
| --- | --- | --- |
| Prompt injection | no model decides actions; tools only search the book and do algebra | a reply can quote an unrelated passage |
| Code in an equation | own parser, no `eval` | none found |
| Database injection | parameterised queries | |
| Huge or hostile upload | 2 MB and 4 million pixel limits | image library bugs: keep Pillow updated |
| Flooding | 120 requests a minute per IP | per process only; a whole school behind one address shares it |
| Guessing a student code | nothing | someone can add false attempts; needs real sign-in |
| Stolen teacher token | constant-time compare, not in the code | one shared token, sent as a header: serve over HTTPS only |
| Swapped model file | registry checks a hash; weights load with `weights_only` | the app loads `ATLAS_OCR` directly, not through the registry |
| Missed distress message | phrase list and a helpline message | misses indirect wording; nobody is alerted |
