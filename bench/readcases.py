"""Original, read-only repository-comprehension fixtures."""

CASES = [
    dict(
        name="feature-routing",
        files={
            "dashboard.ts": """import { flags } from "./flags";
import { candidates } from "./widgets";

export const visible = candidates.filter(w =>
  (!w.requires || flags[w.requires] === true) &&
  (!w.hideWhen || flags[w.hideWhen] !== true)
).map(w => w.id);
""",
            "flags.ts": """export const flags: Record<string, boolean> = {
  inbox: true,
  analytics: false,
  beta: true,
  maintenance: false,
};
""",
            "widgets.ts": """export const candidates = [
  {id: "summary", requires: "inbox"},
  {id: "reports", requires: "analytics"},
  {id: "preview", requires: "beta", hideWhen: "maintenance"},
  {id: "legacy", requires: "inbox", hideWhen: "beta"},
  {id: "settings"},
];
""",
        },
        question="What are the values of visible, in order? Give a comma-separated list of widget IDs with no brackets.",
        answer="summary,preview,settings",
    ),
    dict(
        name="invoice-adjustment",
        files={
            "invoice.ts": """import { adjustment } from "./pricing";

const lines = [
  {sku: "paper", cents: 400, qty: 3},
  {sku: "pen", cents: 250, qty: 2},
  {sku: "clip", cents: 100, qty: 6},
];
export const total = lines.reduce(
  (sum, item) => sum + item.qty * (item.cents - adjustment(item.sku, item.qty)),
  0,
);
""",
            "pricing.ts": """const reductions: Record<string, [number, number]> = {
  paper: [4, 50],
  pen: [2, 25],
  clip: [5, 10],
};

// A reduction applies per unit when the whole line reaches the threshold.
export function adjustment(sku: string, qty: number): number {
  const entry = reductions[sku];
  return entry && qty >= entry[0] ? entry[1] : 0;
}
""",
        },
        question="What is the exported total, in cents? Give a single base-10 integer.",
        answer="2190",
    ),
    dict(
        name="session-expiry",
        files={
            "session.ts": """import { policy } from "./policy.js";
import { stored } from "./stored.js";

const now = 1700; // seconds
export const invalid = stored.filter(s => {
  const idle = now - s.lastActive;
  return idle >= policy.idleSeconds ||
    now - s.created > policy.maxAgeSeconds;
}).map(s => s.id);
""",
            "policy.js": """export const policy = {
  idleSeconds: 120,
  maxAgeSeconds: 600,
};
""",
            "stored.js": """export const stored = [
  {id: "a", created: 1400, lastActive: 1580},
  {id: "b", created: 1100, lastActive: 1690},
  {id: "c", created: 1099, lastActive: 1690},
  {id: "d", created: 1590, lastActive: 1590},
  {id: "e", created: 1400, lastActive: 1579},
];
""",
        },
        question="Which session IDs appear in invalid, in order? Give a comma-separated list with no brackets.",
        answer="a,c,e",
    ),
    dict(
        name="retry-budget",
        files={
            "Queue.swift": """// The delay(for:) helper is in Retry.swift.
struct Job {
    let id: String
    let attempts: Int
    let remainingSeconds: Int
}

let jobs = [
    Job(id: "Mail", attempts: 2, remainingSeconds: 12),
    Job(id: "Sync", attempts: 1, remainingSeconds: 5),
    Job(id: "Export", attempts: 3, remainingSeconds: 19),
    Job(id: "Index", attempts: 0, remainingSeconds: 2),
]
let ready = jobs.filter { delay(for: $0.attempts) <= $0.remainingSeconds }
    .map { $0.id }
""",
            "Retry.swift": """func delay(for attempts: Int) -> Int {
    let schedule = [2, 6, 12, 24]
    return schedule[min(attempts, schedule.count - 1)]
}
""",
        },
        question="What are the job IDs in ready, in order? Give a comma-separated list with no brackets.",
        answer="Mail,Index",
    ),
    dict(
        name="shipment-count",
        files={
            "report.sql": """-- Tables and rows are supplied by shipments.sql and inspections.sql.
SELECT COUNT(*) AS ready_count
FROM shipments AS s
LEFT JOIN inspections AS i ON i.shipment_id = s.id
WHERE s.status = 'queued'
  AND (i.passed = 1 OR i.shipment_id IS NULL);
""",
            "shipments.sql": """CREATE TABLE shipments(id INTEGER PRIMARY KEY, status TEXT);
INSERT INTO shipments VALUES
    (1, 'queued'), (2, 'queued'), (3, 'queued'),
    (4, 'sent'), (5, 'queued');
""",
            "inspections.sql": """CREATE TABLE inspections(shipment_id INTEGER PRIMARY KEY, passed INTEGER);
INSERT INTO inspections VALUES
    (1, 1), (2, 0), (4, 1), (5, NULL);
""",
        },
        question="With these fixtures loaded into an empty SQLite database, what integer does ready_count return?",
        answer="2",
    ),
    dict(
        name="config-precedence",
        files={
            "client.js": """import { defaults } from "./defaults.js";
import { regional } from "./regional.js";

const opts = {...defaults, ...regional};
const endpoint = opts.secure ? "https" : "http";
const port = opts.port ?? 443;
export const url = endpoint + "://" + opts.host + ":" + port + opts.path;
""",
            "defaults.js": """export const defaults = {
  secure: true,
  host: "example.test",
  port: 8080,
  path: "/api",
};
""",
            "regional.js": """export const regional = {
  host: "eu.example.test",
  port: null,
  path: "/status",
};
""",
        },
        question="What exact string is exported as url? Give the full URL.",
        answer="https://eu.example.test:443/status",
    ),
    dict(
        name="permission-resolution",
        files={
            "access.ts": """import { rolePerms } from "./roles";
import { overrides } from "./overrides";

const actions = ["view", "publish", "archive", "invite"];
export const granted = actions.filter(action => {
  const override = overrides[action];
  if (override !== undefined) return override;
  return rolePerms.editor.includes(action);
});
""",
            "roles.ts": """export const rolePerms = {
  viewer: ["view"],
  editor: ["view", "publish"],
  owner: ["view", "publish", "archive", "invite"],
};
""",
            "overrides.ts": """export const overrides: Record<string, boolean> = {
  publish: false,
  archive: true,
};
""",
        },
        question="What are the actions in granted, in order? Give a comma-separated list with no brackets.",
        answer="view,archive",
    ),
    dict(
        name="stock-reconciliation",
        files={
            "stock.ts": """import { starting } from "./inventory";
import { movements } from "./movements";

const balance = {...starting};
const applied = new Set<string>();
for (const m of movements) {
  if (applied.has(m.ref)) continue;
  applied.add(m.ref);
  balance[m.sku] = (balance[m.sku] ?? 0) + m.delta;
}
export const reorder = Object.keys(balance).sort().filter(
  sku => balance[sku] < 4
);
""",
            "inventory.ts": """export const starting: Record<string, number> = {
  amber: 7,
  blue: 5,
  copper: 3,
};
""",
            "movements.ts": """export const movements = [
  {ref: "t1", sku: "amber", delta: -3},
  {ref: "t2", sku: "blue", delta: -2},
  {ref: "t2", sku: "blue", delta: -2},
  {ref: "t3", sku: "copper", delta: 1},
  {ref: "t4", sku: "amber", delta: -1},
  {ref: "t5", sku: "dust", delta: 2},
];
""",
        },
        question="What are the SKU names in reorder, in order? Give a comma-separated list with no brackets.",
        answer="amber,blue,dust",
    ),
]
