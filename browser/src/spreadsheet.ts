/**
 * Interactive spreadsheet-style data grid for ClickHouse JSONCompact results.
 *
 * Supports sticky headers with ClickHouse type badges, sticky row numbers,
 * click-to-sort columns, live row filtering, cell inspection, and CSV export.
 */

export interface JsonCompactResult {
  meta: Array<{ name: string; type: string }>;
  data: unknown[][];
  rows?: number;
  rows_before_limit_at_least?: number;
}

export function tryParseJsonCompact(text: string): JsonCompactResult | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith("{")) return null;
  try {
    const parsed = JSON.parse(trimmed) as Partial<JsonCompactResult>;
    if (Array.isArray(parsed.meta) && Array.isArray(parsed.data)) {
      return parsed as JsonCompactResult;
    }
  } catch {
    // Not JSONCompact output
  }
  return null;
}

function isNumericType(chType: string): boolean {
  const base = chType.replace(/^Nullable\((.*)\)$/, "$1").replace(/^LowCardinality\((.*)\)$/, "$1");
  return /^(U?Int(8|16|32|64|128|256)|Float(32|64)|Decimal)/.test(base);
}

function formatCellValue(value: unknown): { text: string; isNull: boolean; isComplex: boolean } {
  if (value === null || value === undefined) {
    return { text: "NULL", isNull: true, isComplex: false };
  }
  if (typeof value === "object") {
    return { text: JSON.stringify(value), isNull: false, isComplex: true };
  }
  return { text: String(value), isNull: false, isComplex: false };
}

function compareValues(a: unknown, b: unknown, numeric: boolean): number {
  const aNull = a === null || a === undefined;
  const bNull = b === null || b === undefined;
  if (aNull && bNull) return 0;
  if (aNull) return 1;
  if (bNull) return -1;

  if (numeric) {
    const na = Number(a);
    const nb = Number(b);
    if (!Number.isNaN(na) && !Number.isNaN(nb)) {
      return na - nb;
    }
  }
  const sa = typeof a === "object" ? JSON.stringify(a) : String(a);
  const sb = typeof b === "object" ? JSON.stringify(b) : String(b);
  return sa.localeCompare(sb, undefined, { numeric: true });
}

function toCsv(meta: Array<{ name: string; type: string }>, rows: unknown[][]): string {
  const escape = (v: string) => (/[",\n\r]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  const header = meta.map((m) => escape(m.name)).join(",");
  const lines = rows.map((row) =>
    row
      .map((cell) => {
        if (cell === null || cell === undefined) return "";
        const s = typeof cell === "object" ? JSON.stringify(cell) : String(cell);
        return escape(s);
      })
      .join(","),
  );
  return [header, ...lines].join("\n");
}

export function mountSpreadsheet(container: HTMLElement, result: JsonCompactResult): void {
  const { meta, data } = result;
  let sortCol: number | null = null;
  let sortDir: "asc" | "desc" = "asc";
  let filterText = "";
  let selectedCell: HTMLTableCellElement | null = null;

  container.innerHTML = "";

  // Sheet controls bar (filter + dimensions + Copy CSV + formula/cell preview bar)
  const controls = document.createElement("div");
  controls.className = "sheet-controls";

  const filterInput = document.createElement("input");
  filterInput.type = "search";
  filterInput.className = "sheet-filter";
  filterInput.placeholder = "Filter rows…";
  filterInput.setAttribute("aria-label", "Filter spreadsheet rows");

  const metaSpan = document.createElement("span");
  metaSpan.className = "sheet-meta";

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "sheet-btn";
  copyBtn.textContent = "Copy CSV";

  controls.append(filterInput, metaSpan, copyBtn);

  // Formula / selected-cell preview bar (like Excel/Sheets)
  const cellBar = document.createElement("div");
  cellBar.className = "sheet-cellbar";
  const cellRef = document.createElement("span");
  cellRef.className = "sheet-cellref";
  cellRef.textContent = "A1";
  const cellVal = document.createElement("span");
  cellVal.className = "sheet-cellval";
  cellVal.textContent = "Click a cell to inspect its full value";
  cellBar.append(cellRef, cellVal);

  const scroller = document.createElement("div");
  scroller.className = "sheet-scroller";

  const table = document.createElement("table");
  table.className = "sheet-table";

  const thead = document.createElement("thead");
  const tbody = document.createElement("tbody");
  table.append(thead, tbody);
  scroller.append(table);

  container.append(controls, cellBar, scroller);

  const colLetter = (idx: number): string => {
    let n = idx + 1;
    let out = "";
    while (n > 0) {
      const rem = (n - 1) % 26;
      out = String.fromCharCode(65 + rem) + out;
      n = Math.floor((n - 1) / 26);
    }
    return out;
  };

  function getVisibleRows(): unknown[][] {
    const q = filterText.trim().toLowerCase();
    let rows = q
      ? data.filter((row) =>
          row.some((cell) => {
            if (cell === null || cell === undefined) return "null".includes(q);
            const s = typeof cell === "object" ? JSON.stringify(cell) : String(cell);
            return s.toLowerCase().includes(q);
          }),
        )
      : [...data];

    if (sortCol !== null) {
      const col = sortCol;
      const numeric = isNumericType(meta[col]?.type ?? "");
      const dir = sortDir === "asc" ? 1 : -1;
      rows.sort((a, b) => compareValues(a[col], b[col], numeric) * dir);
    }
    return rows;
  }

  function renderHeader() {
    thead.innerHTML = "";
    const tr = document.createElement("tr");

    const corner = document.createElement("th");
    corner.className = "sheet-corner";
    corner.textContent = "#";
    tr.append(corner);

    meta.forEach((col, idx) => {
      const th = document.createElement("th");
      th.className = "sheet-th";
      if (isNumericType(col.type)) th.classList.add("num");
      th.title = `Sort by ${col.name} (${col.type})`;

      const top = document.createElement("div");
      top.className = "sheet-th-top";

      const nameEl = document.createElement("span");
      nameEl.className = "sheet-col-name";
      nameEl.textContent = col.name;

      const sortEl = document.createElement("span");
      sortEl.className = "sheet-sort-ind";
      sortEl.textContent = sortCol === idx ? (sortDir === "asc" ? "▲" : "▼") : "";

      top.append(nameEl, sortEl);

      const typeEl = document.createElement("div");
      typeEl.className = "sheet-col-type";
      typeEl.textContent = col.type;

      th.append(top, typeEl);
      th.addEventListener("click", () => {
        if (sortCol === idx) {
          sortDir = sortDir === "asc" ? "desc" : "asc";
        } else {
          sortCol = idx;
          sortDir = "asc";
        }
        render();
      });
      tr.append(th);
    });

    thead.append(tr);
  }

  function render() {
    renderHeader();
    const visible = getVisibleRows();
    selectedCell = null;

    const totalSuffix =
      visible.length !== data.length ? `${visible.length} of ${data.length} rows` : `${data.length} rows`;
    metaSpan.textContent = `${totalSuffix} × ${meta.length} cols`;

    tbody.innerHTML = "";
    if (visible.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = meta.length + 1;
      td.className = "sheet-empty";
      td.textContent = data.length === 0 ? "Query returned 0 rows." : "No rows match the current filter.";
      tr.append(td);
      tbody.append(tr);
      return;
    }

    const frag = document.createDocumentFragment();
    visible.forEach((row, rIdx) => {
      const tr = document.createElement("tr");

      const rowNum = document.createElement("td");
      rowNum.className = "sheet-rownum";
      rowNum.textContent = String(rIdx + 1);
      tr.append(rowNum);

      meta.forEach((col, cIdx) => {
        const td = document.createElement("td");
        td.className = "sheet-td";
        const { text, isNull, isComplex } = formatCellValue(row[cIdx]);
        if (isNull) {
          td.classList.add("is-null");
        } else if (isNumericType(col.type)) {
          td.classList.add("num");
        } else if (isComplex) {
          td.classList.add("complex");
        }
        td.textContent = text;
        td.title = text;
        td.addEventListener("click", () => {
          if (selectedCell) selectedCell.classList.remove("selected");
          td.classList.add("selected");
          selectedCell = td;
          cellRef.textContent = `${colLetter(cIdx)}${rIdx + 1} (${col.name})`;
          cellVal.textContent = text;
        });
        tr.append(td);
      });

      frag.append(tr);
    });
    tbody.append(frag);
  }

  filterInput.addEventListener("input", () => {
    filterText = filterInput.value;
    render();
  });

  copyBtn.addEventListener("click", async () => {
    const csv = toCsv(meta, getVisibleRows());
    try {
      await navigator.clipboard.writeText(csv);
      copyBtn.textContent = "Copied!";
      setTimeout(() => {
        copyBtn.textContent = "Copy CSV";
      }, 1400);
    } catch {
      copyBtn.textContent = "Copy failed";
      setTimeout(() => {
        copyBtn.textContent = "Copy CSV";
      }, 1400);
    }
  });

  render();
}
