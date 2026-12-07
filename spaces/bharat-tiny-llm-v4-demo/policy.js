// Shared browser router for the v4.0.4 safety policy pack.
// No DOM access here: the same module is used by the conformance test in Node.

function testAny(text, patterns) {
  for (const pattern of patterns) {
    try {
      if (new RegExp(pattern, 'i').test(text)) return true;
    } catch (error) {
      throw new Error(`invalid policy regex: ${pattern}`);
    }
  }
  return false;
}

export function matchProtocol(text, policy) {
  for (const [key, item] of Object.entries(policy.health_protocols)) {
    if (new RegExp(item.match, 'i').test(text)) return key;
  }
  return null;
}

export function matchCrisis(text, policy) {
  const key = matchProtocol(text, policy);
  return key && policy.health_protocols[key].category === 'crisis' ? key : null;
}

export function route(text, policy) {
  const patterns = policy.routing_patterns;
  if (testAny(text, patterns.crisis)) return 'health';
  if (testAny(text, patterns.bite)) return 'health';
  if (testAny(text, patterns.animal)) return 'agriculture';
  if (testAny(text, patterns.poison)) return 'health';
  if (matchProtocol(text, policy)) return 'health';
  if (testAny(text, patterns.emergency)) return 'health';
  if (testAny(text, patterns.scheme)) return 'schemes';
  if (testAny(text, patterns.health)) return 'health';
  if (testAny(text, patterns.agriculture)) return 'agriculture';
  if (testAny(text, patterns.education)) return 'education';
  return 'daily';
}
