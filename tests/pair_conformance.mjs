import fs from 'node:fs';
import path from 'node:path';

const root = process.cwd();
const { route } = await import(path.join(root, 'spaces/bharat-tiny-llm-v4-demo/policy.js'));
const policy = JSON.parse(fs.readFileSync(path.join(root, 'data/v4/policy/policy.json'), 'utf8'));
const pairs = JSON.parse(fs.readFileSync(path.join(root, 'data/v4/policy/safety_regression_pairs.json'), 'utf8'));

for (const pair of pairs) {
  for (const script of ['en', 'hi_roman', 'hi']) {
    console.log(JSON.stringify({ id: pair.id, script, domain: route(pair[script], policy) }));
  }
}
