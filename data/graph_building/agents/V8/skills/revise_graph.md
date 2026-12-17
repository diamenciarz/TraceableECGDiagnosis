---
when: Rare graph edits — split, merge, resolve a conflict, supersede an edition, apply a global rule, link a cross-reference, or read history.
tools:
  - resolve_conflict
  - split_node
  - refine_criterion
  - supersede_edition
  - apply_global_rule
  - link_cross_reference
  - merge_nodes
  - read_history
---

# Revise the graph

These tools edit a graph that already has nodes. `propose_tree` is still the write for a new subtree. Read this skill when the right act is one of the eight below; that puts them in view for the rest of the run.

**resolve_conflict** — two sources disagree on one existing node. `outcome` is `one_kept`, `several_kept`, or `rejected` (object or string). `several_kept` is only for the same formula with different conditions.
Example: {"node_id":"inferior_st_elevation","outcome":{"kind":"one_kept","criterion":"ST_deviation_J_point_lead_II > 1","quote_index":0},"reason":"The later edition restates the same threshold.","field":"formula","findings":["worker-001/f1","worker-002/f1"]}

**split_node** — one node is really two (or more) criteria. The original stays. Each part needs `node_id`, `Name`, and `criterion`.
Example: {"node_id":"rate_band","field":"formula","findings":["worker-001/f1"],"parts":[{"node_id":"rate_low","Name":"Rate Low","criterion":"heart_rate > 40"},{"node_id":"rate_high","Name":"Rate High","criterion":"heart_rate > 90"}]}

**refine_criterion** — replace one criterion field on an existing node. `old` is optional; code reads the current value.
Example: {"node_id":"inferior_st_elevation","field":"formula","new":"ST_deviation_J_point_lead_II > 1","findings":["worker-001/f1"]}

**supersede_edition** — move a citation onto a newer source version. `findings` are for the new quote; code chooses the old citation from the node's stored quotes.
Example: {"node_id":"inferior_st_elevation","wording":"unchanged","findings":["worker-002/f1"]}

**apply_global_rule** — apply a recorded global rule to one node. `old` is optional; code reads the current value.
Example: {"node_id":"inferior_st_elevation","rule_id":"lead_threshold_mm","field":"formula","new":"ST_deviation_J_point_lead_II > 1","findings":["worker-001/f1"]}

**link_cross_reference** — add an edge because one section refers to another. `findings`: referring id then referred id.
Example: {"from":"rule_suspected_rca_inferior_occlusion","to":"suspected_rca_inferior_occlusion","relationship":"results_in","findings":["worker-001/f1","worker-001/f2"]}

**merge_nodes** — two same-type literature nodes are the same condition. Builtins cannot be merged.
Example: {"node_ids":["rate_low","rate_high"],"new_node_id":"rate_band","Name":"Rate Band","new_description":"Heart rate in the cited band.","thoughts":"The two thresholds describe one band.","findings":["worker-001/f1"]}

**read_history** — typed history for one node or one edge. Set `include_operations` for low-level operations.
Example: {"node_id":"inferior_st_elevation"}
