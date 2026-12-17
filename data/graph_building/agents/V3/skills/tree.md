# Draft

A connected subtree is one `propose_tree`. That call patches this run's one draft, keyed by `node_id`, then tries to commit it. A failure keeps the draft and lists the problems. The next `propose_tree` patches the same draft. `view_draft` shows every draft node with fields, edges, and open problems. `remove_from_draft(node_ids)` drops nodes; `discard_draft()` clears it.

State `action` on every node: `add` for a node that is not on the graph and not already in the draft, `modify` for a node on the graph or only in the draft. Duplicate `node_id` entries merge (lists combine; a real conflict names the field).

`define_*` and `modify_*` change nodes of one type that are already written. A script stays `define_ecg_script`.
