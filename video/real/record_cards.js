#!/usr/bin/env node
// mcp-card.mp4 (shot 17b when no nexus claude transcript is there, 12 s): a Studio card with the real MCP config
// block of README.md ("Use it from a coding agent") and the real tool names of src/robocensus/mcp_tools.py.
//
//   node video/real/record_cards.js
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { REAL, ATLAS, OUT, STILLS, FPS, SIZE, encoder, shotFor } = require('./lib');

const SOURCE = '<b>real config</b> · README.md and src/robocensus/mcp_tools.py';

function mcpSpec() {
  const readme = fs.readFileSync(path.join(ATLAS, 'README.md'), 'utf8');
  const block = [...readme.matchAll(/```json\n([\s\S]*?)```/g)].map((m) => m[1]).find((b) => b.includes('"mcpServers"'));
  if (!block) throw new Error('README.md: no ```json block with "mcpServers"');
  const code = fs.readFileSync(path.join(ATLAS, 'src', 'robocensus', 'mcp_tools.py'), 'utf8');
  const tools = [...code.matchAll(/^def (census_\w+)\(/gm)].map((m) => m[1]);
  if (tools.length < 2) throw new Error('src/robocensus/mcp_tools.py: tools not found');
  return { config: block.replace(/\n$/, ''), configFrom: 'README.md', tools, toolsFrom: 'mcp_tools.py',
    foot: 'uv sync --extra mcp · stdio · the tools read the committed data/ files' };
}

async function main() {
  const clip = 'mcp-card.mp4';
  const edl = shotFor(clip);
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
    await page.goto('file://' + path.join(REAL, 'frame.html'));
    await page.evaluate((o) => window.setup(o), { shell: { ...edl.shell, source: SOURCE }, mcp: mcpSpec() });
    const enc = encoder(path.join(OUT, clip));
    const frames = Math.round(edl.len * FPS);
    let png = null;
    for (let f = 0; f < frames; f++) {
      await page.evaluate((t) => window.seek(t), f / FPS);
      png = await page.screenshot({ type: 'png' });
      await enc.write(png);
    }
    await enc.end();
    fs.mkdirSync(STILLS, { recursive: true });
    fs.writeFileSync(path.join(STILLS, 'mcp-card-last.png'), png);
    console.log(`${clip}  ${edl.len} s (shot ${edl.n})`);
  } finally {
    await browser.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
