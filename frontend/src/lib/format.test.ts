import { describe, expect, it } from "vitest";
import { cell, metricValue, num, pValue, short } from "./format";

describe("format", () => {
  it("keeps useful precision at every scale", () => {
    expect([num(1234567), num(1234.6), num(123.456), num(3.14159), num(0.01234), num(0.00001234), num(null), num(NaN)])
      .toEqual(["1,234,567", "1,235", "123.5", "3.14", "0.012", "1.2e-5", "–", "–"]);
  });
  it("never prints p = 0", () => expect(pValue(1e-30)).toBe("p < 0.001"));
  it("shows errors in target units and scores to three places", () => {
    expect(metricValue("rmse", 118.92)).toBe("118.9");
    expect(metricValue("roc_auc", 0.77512)).toBe("0.775");
    expect(metricValue("coverage", 0.9)).toBe("90.0%");
  });
  it("renders cells and axis ticks", () => {
    expect([cell(null), cell(true), cell(1.123456)]).toEqual(["", "true", "1.1235"]);
    expect(short(1250000)).toBe("1.3M");
  });
});
