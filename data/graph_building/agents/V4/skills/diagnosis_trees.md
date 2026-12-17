# Encode one condition

Read the criteria, then write the tree as one `propose_tree`. You may encode what this excerpt supports and open the next section before the tree is finished.

Include every new node in that call. Leave a node out only when you are certain it is already on the graph. The Diagnosis is one of those nodes. A `results_in` target, a `qualifies` target, and every formula name is a `node_name` in this call or a node already on the graph.

1. Tracing predicates as **ECG** parents.
2. Subject fields as **Patient** leaves, combinations of those fields as **Patient** parents.
3. The **Diagnosis**.
4. A **Rule** that mixes those parents and `results_in` that Diagnosis.
5. Remaining prose as **Qualifiers**. Choose `activation`: `triggered` when the comment applies only after a Rule or another Qualifier, `always` when it should travel with the node. The qualifiers skill has the examples.

Reuse a ledger name when it is the same condition. Add a condition the ledger missed, or a clearer book wording, and record that on the ledger.

If the current editions contradict a node already on the graph, delete it. Keep nodes that still match the text.
