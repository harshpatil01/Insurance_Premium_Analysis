import test from "node:test";
import assert from "node:assert/strict";
import { parse, metrics, csv, example } from "../docs/model.mjs";
const rows = parse("actual,A,B\n100,90,100\n200,210,220");
test("opposite misses cancel only in net error", () => {
  const a = metrics(rows, 1, 1000);
  assert.deepEqual(
    [a.mae, a.rmse, a.net, a.under, a.within],
    [1000, 1000, 0, 1, 2],
  );
  assert.equal(metrics(rows, 1, 999).within, 0);
});
test("largest miss keeps original row number", () => {
  const b = metrics(rows, 2, 1000);
  assert.equal(b.errors[0].id, 2);
  assert.equal(b.rmse, Math.sqrt(2000000));
  assert.equal(
    csv(rows, 1000).split("\r\n")[2],
    "B,2,10.00,10.00,14.14,20.00,1,0",
  );
});
test("decimal commas and reordered headers", () => {
  assert.deepEqual(parse("B;actual;A\n1,30;0;2,40"), [[0, 240, 130]]);
});
test("rejects extra and malformed fields", () => {
  for (const t of [
    "actual,A,B,id\n1,2,3,4",
    "actual,A,B\n1,,3",
    "actual,A,B\n1,-1,0",
    "actual,A,B\n1,2,3.456",
  ])
    assert.throws(() => parse(t));
});
test("sample summary includes every row", () => {
  for (const col of [1, 2])
    assert.equal(metrics(example(), col, 0).errors.length, 24);
});
