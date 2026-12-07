import fs from 'node:fs';
import path from 'node:path';

const root = process.cwd();
const { route } = await import(path.join(root, 'spaces/bharat-tiny-llm-v4-demo/policy.js'));
const policy = JSON.parse(fs.readFileSync(path.join(root, 'data/v4/policy/policy.json'), 'utf8'));
const cases = JSON.parse(fs.readFileSync(path.join(root, 'data/v4/policy/conformance_cases.json'), 'utf8'));

for (const item of cases) {
  console.log(JSON.stringify({ text: item.text, domain: route(item.text, policy) }));
}
