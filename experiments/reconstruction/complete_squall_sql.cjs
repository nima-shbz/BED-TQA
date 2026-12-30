#!/usr/bin/env node
/* Apply SQuALL's released SQL-completion evaluator without modifying upstream files. */

"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");


function loadOfficialEvaluator(checkout) {
  const evaluatorPath = path.join(checkout, "eval", "evaluator.js");
  const parserPath = path.join(checkout, "eval", "sql-parser");
  const parserPackage = require(parserPath);

  function expressStub() {
    return {
      use() {},
      get() {},
      listen() {},
    };
  }
  expressStub.json = () => () => {};

  const context = vm.createContext({
    console: { log() {}, error() {} },
    require(name) {
      if (name === "sql-parser-mistic") return parserPackage;
      if (name === "express") return expressStub;
      throw new Error(`Unexpected dependency in official evaluator: ${name}`);
    },
  });
  vm.runInContext(fs.readFileSync(evaluatorPath, "utf8"), context, {
    filename: evaluatorPath,
  });
  return context;
}


function complete(context, sql, isList) {
  let tokens = context.lexer.tokenize(sql);
  tokens = tokens.map((token) => {
    if (token[0] === "LITERAL" && token[1].toUpperCase() === "PRESENT_REF") {
      return ["NUMBER", "2014", token[2], token[3]];
    }
    return token;
  });
  const tree = context.parser.parse(tokens);
  context.query_notnull(tree, isList);
  return tree.toString();
}


function main() {
  const checkout = process.argv[2];
  if (!checkout) {
    throw new Error("usage: complete_squall_sql.cjs SQUALL_CHECKOUT < requests.jsonl");
  }
  const context = loadOfficialEvaluator(path.resolve(checkout));
  const lines = fs.readFileSync(0, "utf8").split(/\r?\n/).filter(Boolean);
  for (const line of lines) {
    const request = JSON.parse(line);
    const result = {
      id: request.id,
      sql: complete(context, request.sql, request.is_list),
    };
    process.stdout.write(`${JSON.stringify(result)}\n`);
  }
}


main();
