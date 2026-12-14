# What the app keeps

| What | Where | How long |
| --- | --- | --- |
| Student code, skill, right or wrong, kind of mistake | SQLite (`ATLAS_DB`, memory by default) | until a teacher deletes the student |
| Recent questions and replies (up to 512), for speed | server memory | until restart |
| IP addresses, for the rate limit | server memory | until restart |
| Request paths, including `/api/next/<student code>` | web server logs | set by whoever runs it |
| Photos | used for the request only | large ones may be spooled to a temporary file while being read |

No names, emails or ages are asked for. A student code is not a password.

## Before real students use it

Not done, and required: consent from a parent or school, a named adult for safeguarding
(the app does not alert anyone), a retention period, a way for a family to see and delete data,
and a legal review for where it runs (in India the DPDP Act has specific rules for children).

`tutor/privacy.py` adds noise to counts before sharing them. With epsilon 1 the average error on
a count is about 1. It is not yet used by any endpoint.
