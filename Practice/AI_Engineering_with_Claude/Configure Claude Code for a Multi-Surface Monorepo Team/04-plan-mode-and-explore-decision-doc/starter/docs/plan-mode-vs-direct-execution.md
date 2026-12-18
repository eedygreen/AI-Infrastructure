# Plan mode vs. direct execution — team decision guide

Choosing between Claude Code's **plan mode** (investigate and propose before changing anything) and **direct execution** (change code immediately) is the single biggest leverage point in how the team uses the harness day-to-day. The wrong mode at either extreme costs us: plan mode for trivial fixes is friction; direct execution for architectural changes burns context and produces rework.

> *Anchor talk: Knight-Webb, "SWE Is Becoming Plan and Review" — cited in the Module 8 curriculum's anchor-talks table as the framing for this decision. (Source: Course 1 Module 8 curriculum doc, anchor-talks table.)*

This doc walks four concrete decisions against our codebase: one plan-mode example, one direct-execution example, one Explore-subagent example, and one combined-workflow example.

---

## 1. Plan-mode example

**Task:** three React components currently each duplicate the "load the cart, compute the total, expose a setter" pattern: `src/components/Cart/Cart.tsx`, `src/components/Checkout/Checkout.tsx`, and `src/components/MiniCart/MiniCart.tsx`. We want to extract a shared `useCart(userId)` hook into a new file under src/hooks/ and update all three call sites.

**Why plan mode:** this is exactly the shape Task 3.4 calls out — *large-scale changes, multiple valid approaches, architectural decisions, multi-file modifications*. Three components change. The hook's API has at least two reasonable shapes: should it return `{ items, total, setQuantity }` (a flat tuple) or `{ items, derived: { total, count }, actions: { setQuantity } }` (a grouped object)? Should the hook own the loading state, or should each call site? Should `MiniCart` skip the setter to avoid pulling in unused dependencies?

Plan mode lets us answer those questions before touching code. The agent reads all three components, proposes one hook shape with justification, and the team decides yes/no — no wasted edits.

**The Knight-Webb principle:** plan mode here also **prevents costly rework**. If we direct-executed and the chosen API didn't suit `MiniCart`'s lighter needs, we'd refactor the hook a second time and lose the change history's clarity.
---

## 2. Direct-execution example

**Task:** clamp the request body so a malicious or buggy client cannot submit `quantity: -3` and decrement inventory. One function: `handle` in `src/api/orders/handler.ts`. The fix lives entirely inside that function (or its schema in `src/api/_schemas/orders.ts` — a single line either way).

**Why direct execution:** Task 3.4 calls out *simple, well-scoped changes (e.g., adding a single validation check to one function)* as the canonical case. There is one function to change, one validation rule to add, no architectural decision, no API surface debate. Plan mode here would slow the change without adding signal.

**The bar for "direct execution":** I (the author) already know what the diff looks like before invoking Claude. If you can describe the change in one sentence and predict the patch, skip planning.

---

## 3. Explore-subagent example

<!--
TODO: Write an Explore-subagent worked example. Requirements:

  - A real discovery task in this codebase. A natural candidate: "find every
    place we call `processRefund`" — the answer touches src/api/orders/refund.ts,
    src/api/billing/issue.ts, and src/services/payment.ts. Confirm the files
    and the call sites exist before referencing them.

  - State the reasoning that maps to Task 3.4: isolating verbose discovery output
    and returning summaries to preserve main conversation context.

  - REFERENCE THE SCRATCHPAD PATTERN (Architect's Playbook). The Explore sub-agent
    should write its working notes to a scratchpad file (e.g. tmp/refund-callsites.md)
    so the inventory survives the main session's context window. Name it
    explicitly — "scratchpad pattern" should appear in your text.
-->

---

## 4. Combined workflow — plan mode for investigation, then direct execution

<!--
TODO: Write a combined-workflow worked example. This is the most subtle of the
      four — developers often see plan mode and direct execution as binary. The
      combined workflow uses plan mode for the DISCOVERY part (where you don't
      yet know the call-site list) and direct execution for the MECHANICAL part
      (where the rename is keystrokes once the list is known).

      Requirements:

      - A real change in this codebase where investigation should precede edits.
        A natural anchor: renaming `ordersRepo.findById` → `ordersRepo.getById`
        in src/db/orders.ts to align with a team naming convention
        (get* for single-row reads, find* for multi-row). The investigation
        question is "where is findById called, and are any of them dynamic
        (constructed string lookups grep would miss)?" — plan mode handles that.
        Once the call-site list is in hand, the rename itself is mechanical:
        direct execution.

      - State the reasoning that maps to Task 3.4: "Combining plan mode for
        investigation with direct execution for implementation."

      - Show the flow as a 3-step sequence: (1) plan mode investigates and
        proposes; (2) you approve the plan; (3) direct execution applies the
        rename and runs tests.
-->

---

## Quick reference

| Situation | Mode |
|-----------|------|
| Single function, fix is obvious, you can predict the diff | Direct execution |
| Multi-file refactor, API shape is debatable | Plan mode |
| Discovery / inventory across the codebase, you'll throw away the intermediate steps | Explore subagent |
| Investigation-then-mechanical-change | Plan mode → direct execution |
| Architectural decision (which database, which queue) | Plan mode, possibly with a fork to compare options |

When in doubt: plan mode is recoverable (you can switch to execution), but direct execution on a complex change is not. Default to plan when uncertain.
