/**
 * Built-in sample CSV datasets for the Guided Studio (/studio).
 * Every dataset is real CSV text so it flows through the exact same chdb-wasm
 * ingestion pipeline as user-uploaded CSV files.
 */

export interface SampleDataset {
  id: string;
  name: string;
  badge: string;
  description: string;
  recommendedOp: "forecast" | "anomalies";
  filename: string;
  csv: string;
}

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function addDays(base: Date, days: number): string {
  const d = new Date(base.getTime() + days * 86_400_000);
  return `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())}`;
}

function addHours(base: Date, hours: number): string {
  const d = new Date(base.getTime() + hours * 3_600_000);
  return `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())} ${pad2(d.getUTCHours())}:00`;
}

// Deterministic pseudo-noise so sample datasets are reproducible
function noise(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
}

function buildRetailSalesCsv(): string {
  const start = new Date("2026-01-05T00:00:00Z"); // Monday
  const lines = ["date,revenue,units_sold,ad_spend,is_promo,is_holiday"];
  const histDays = 112;
  const futureDays = 14;

  for (let i = 0; i < histDays + futureDays; i++) {
    const date = addDays(start, i);
    const dow = i % 7;
    const isWeekend = dow === 5 || dow === 6;
    const isPromo = (i % 14 === 4 || i % 14 === 5) ? 1 : 0;
    const isHoliday = (i === 28 || i === 63 || i === 98 || i === 119) ? 1 : 0;

    if (i < histDays) {
      const trend = 1200 + i * 3.8;
      const weekly = isWeekend ? 340 : (dow === 0 ? -120 : 40 * Math.sin((dow / 7) * Math.PI * 2));
      const promoLift = isPromo ? 420 : 0;
      const holidayLift = isHoliday ? 580 : 0;
      const adSpend = Math.round((220 + (isPromo ? 160 : 0) + (isWeekend ? 60 : 0) + 25 * noise(i + 7)) * 10) / 10;
      const revenue = Math.round((trend + weekly + promoLift + holidayLift + 0.65 * adSpend + 45 * noise(i + 1)) * 100) / 100;
      const units = Math.max(10, Math.round(revenue / 24.5 + 3 * noise(i + 31)));
      lines.push(`${date},${revenue},${units},${adSpend},${isPromo},${isHoliday}`);
    } else {
      // Trailing future rows: target & past-only ad_spend blank, known-future calendar covariates populated!
      lines.push(`${date},,,,${isPromo},${isHoliday}`);
    }
  }
  return lines.join("\n");
}

function buildApiLatencyCsv(): string {
  const start = new Date("2026-06-01T00:00:00Z");
  const lines = ["timestamp,p95_latency_ms,requests_per_sec,error_rate,deploy_flag"];
  const totalHours = 144; // 6 days hourly

  for (let i = 0; i < totalHours; i++) {
    const ts = addHours(start, i);
    const hour = i % 24;
    const diurnal = Math.sin(((hour - 8) / 24) * Math.PI * 2);
    const rps = Math.round((420 + 210 * diurnal + 18 * noise(i + 11)) * 10) / 10;
    const deployFlag = (i === 92 || i === 128) ? 1 : 0;

    let latency = 48 + 16 * diurnal + 0.03 * rps + 3.2 * noise(i + 3);
    let errRate = Math.max(0.05, 0.35 + 0.1 * diurnal + 0.08 * noise(i + 19));

    // Inject two clear anomalies: a sudden spike at hour 93 (post-deploy) and a degradation at hours 129-130
    if (i === 93) {
      latency += 165;
      errRate += 6.2;
    } else if (i === 129 || i === 130) {
      latency += 110;
      errRate += 3.8;
    }

    lines.push(
      `${ts},${latency.toFixed(2)},${rps.toFixed(1)},${errRate.toFixed(2)},${deployFlag}`,
    );
  }
  return lines.join("\n");
}

function buildEnergyDemandCsv(): string {
  const start = new Date("2026-07-06T00:00:00Z"); // Monday
  const lines = ["timestamp,region,demand_mw,temperature_c,is_weekend"];
  const histHours = 120; // 5 days
  const futureHours = 24; // 1 day known-future weather forecast

  const regions = [
    { name: "North", base: 520, amp: 140, tempBase: 22, seed: 10 },
    { name: "South", base: 740, amp: 210, tempBase: 29, seed: 90 },
  ];

  for (const reg of regions) {
    for (let i = 0; i < histHours + futureHours; i++) {
      const ts = addHours(start, i);
      const hour = i % 24;
      const day = Math.floor(i / 24);
      const isWeekend = day % 7 === 5 || day % 7 === 6 ? 1 : 0;
      const temp = reg.tempBase + 6.5 * Math.sin(((hour - 9) / 24) * Math.PI * 2) + 1.1 * noise(i + reg.seed);

      if (i < histHours) {
        const loadCurve = Math.sin(((hour - 7) / 24) * Math.PI * 2);
        const hvac = Math.max(0, temp - 24) * 14;
        const wkndDrop = isWeekend ? -75 : 0;
        const demand = reg.base + reg.amp * loadCurve + hvac + wkndDrop + 12 * noise(i + reg.seed + 5);
        lines.push(`${ts},${reg.name},${demand.toFixed(1)},${temp.toFixed(1)},${isWeekend}`);
      } else {
        lines.push(`${ts},${reg.name},,${temp.toFixed(1)},${isWeekend}`);
      }
    }
  }
  return lines.join("\n");
}

export const SAMPLE_DATASETS: SampleDataset[] = [
  {
    id: "retail_sales",
    name: "Retail Daily Sales",
    badge: "Forecast + Covariates",
    description: "112 daily rows + 14 future days with promo & holiday calendar flags, revenue, units sold, and past ad spend.",
    recommendedOp: "forecast",
    filename: "retail_daily_sales.csv",
    csv: buildRetailSalesCsv(),
  },
  {
    id: "api_latency",
    name: "API Latency & Traffic",
    badge: "Anomaly Detection",
    description: "144 hourly rows of p95 latency, request rate, error rate, and deploy flags with 2 real incident spikes.",
    recommendedOp: "anomalies",
    filename: "api_latency_hourly.csv",
    csv: buildApiLatencyCsv(),
  },
  {
    id: "energy_demand",
    name: "Regional Energy Demand",
    badge: "Multi-Series + Weather",
    description: "Hourly power demand across North & South regions (120h history + 24h known temperature forecast).",
    recommendedOp: "forecast",
    filename: "regional_energy_demand.csv",
    csv: buildEnergyDemandCsv(),
  },
];
