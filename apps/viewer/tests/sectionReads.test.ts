import { describe, expect, it } from "vitest";

import type { BuilderWorker } from "../src/services/api";
import {
  groupWorkersBySection,
  sectionReadCount,
  withReadCounts,
  workerSectionId,
} from "../src/utils/sectionReads";
import { parseSourceId } from "../src/utils/sourceId";

function worker(partial: Partial<BuilderWorker> & Pick<BuilderWorker, "id" | "status">): BuilderWorker {
  return {
    turn: 0,
    checkpoint_index: 0,
    queue_position: null,
    tool_calls: [],
    prompt_tokens: 0,
    completion_tokens: 0,
    usd: null,
    ...partial,
  };
}

describe("parseSourceId", () => {
  it("parses file/version/index and rejects builtin or malformed ids", () => {
    expect(parseSourceId("Book/V1/12")).toEqual({ fileName: "Book", version: "V1", index: 12 });
    expect(parseSourceId("ECG_Emergency_Decision_Making/V2_draft/8")).toEqual({
      fileName: "ECG_Emergency_Decision_Making",
      version: "V2_draft",
      index: 8,
    });
    expect(parseSourceId("Book/v1/0")).toEqual({ fileName: "Book", version: "v1", index: 0 });
    expect(parseSourceId("-1")).toBeNull();
    expect(parseSourceId("Book/V1/")).toBeNull();
    expect(parseSourceId("not-a-section")).toBeNull();
  });
});

describe("groupWorkersBySection", () => {
  it("groups workers and cache hits by section instead of by turn", () => {
    const groups = groupWorkersBySection(
      [
        worker({ id: "worker-2", status: "finished", turn: 4, section_id: "Book/V1/1" }),
        worker({ id: "worker-1", status: "running", turn: 1, section_id: "Book/V1/1" }),
        worker({
          id: "worker-3",
          status: "queued",
          turn: 2,
          inputs: {
            section_id: "Notes/V1/0",
            section_title: "Caveat",
            visit_kind: "first_visit",
            revisit_reason: "",
            questions: [],
          },
        }),
      ],
      [
        { section_id: "Book/V1/1", question: "cached later", checkpoint_index: 0, turn: 5 },
        { section_id: "Book/V1/2", question: "only cache", checkpoint_index: 0, turn: 3 },
      ],
    );
    expect(groups.map((group) => group.section_id)).toEqual(["Book/V1/1", "Book/V1/2", "Notes/V1/0"]);
    expect(groups[0]?.workers.map((row) => row.id)).toEqual(["worker-1", "worker-2"]);
    expect(groups[0]?.cache_hits).toHaveLength(1);
    expect(groups[1]?.workers).toEqual([]);
    expect(groups[1]?.cache_hits[0]?.question).toBe("only cache");
    expect(groups[2]?.title).toBe("Caveat");
  });

  it("reads section_id from worker.inputs when the top-level field is missing", () => {
    const groups = groupWorkersBySection([
      worker({
        id: "worker-1",
        status: "finished",
        inputs: {
          section_id: "Book/V1/4",
          section_title: "Criteria",
          visit_kind: "first_visit",
          revisit_reason: "",
          questions: [],
        },
      }),
    ]);
    expect(workerSectionId(groups[0]!.workers[0]!)).toBe("Book/V1/4");
    expect(groups[0]?.section_id).toBe("Book/V1/4");
    expect(groups[0]?.file_name).toBe("Book");
    expect(groups[0]?.index).toBe(4);
  });

  it("skips workers with no section id", () => {
    expect(groupWorkersBySection([worker({ id: "worker-1", status: "queued" })])).toEqual([]);
  });

  it("counts ledger visits as reads and keeps worker links on each visit", () => {
    const groups = groupWorkersBySection(
      [worker({ id: "worker-1", status: "finished", section_id: "Book/V1/1" })],
      [],
      {
        sections: {
          "Book/V1/1": {
            revisit_count: 1,
            ask_count: 2,
            visits: [
              { id: "v1", kind: "first_ask", call_id: "ask-1", worker_ids: ["worker-1"] },
              { id: "v2", kind: "re_ask", call_id: "ask-2", worker_ids: [] },
            ],
          },
        },
      },
    );
    expect(groups[0]?.ask_count).toBe(2);
    expect(groups[0]?.revisit_count).toBe(1);
    expect(groups[0]?.visits.map((visit) => visit.kind)).toEqual(["first_ask", "re_ask"]);
    expect(sectionReadCount(groups[0])).toBe(2);
  });
});

describe("withReadCounts", () => {
  it("overlays read counts onto catalog sections and appends extras", () => {
    const files = withReadCounts(
      [{
        file_name: "Book",
        version: "V1",
        sections: [
          { index: 0, title: "Intro", source_id: "Book/V1/0", write_count: 1, writes: [{}] },
          { index: 1, title: "Next", source_id: "Book/V1/1", write_count: 0, writes: [] },
        ],
      }],
      groupWorkersBySection(
        [
          worker({ id: "worker-1", status: "finished", section_id: "Book/V1/1" }),
          worker({ id: "worker-2", status: "finished", section_id: "Notes/V1/0" }),
        ],
        [{ section_id: "Book/V1/1", question: "cached", checkpoint_index: 0, turn: 1 }],
      ),
    );
    expect(files[0]?.sections[0]?.read_count).toBe(0);
    expect(files[0]?.sections[1]?.read_count).toBe(2);
    expect(files[1]).toEqual({
      file_name: "Notes",
      version: "V1",
      sections: [{
        index: 0,
        title: "",
        source_id: "Notes/V1/0",
        write_count: 0,
        writes: [],
        read_count: 1,
      }],
    });
  });
});
