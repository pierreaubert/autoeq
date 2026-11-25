// Run with node scripts/test_report_field_keyboard.cjs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../crates/autoeq-report-wasm/shell/template.html'), 'utf8');
const source = html.slice(html.indexOf('function addFieldDataInspector('), html.indexOf('function appendSection('));
class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.events = {}; this.open = false; this.value = ''; }
    appendChild(node) { this.children.push(node); return node; }
    append(...nodes) { this.children.push(...nodes); }
    setAttribute(key, value) { this.attrs[key] = value; }
    addEventListener(name, callback) { this.events[name] = callback; }
    replaceChildren(...nodes) { this.children = nodes; }
}
const context = {document: {createElement: name => new Element(name)}};
vm.createContext(context);
vm.runInContext(source, context);
const wrap = new Element('div');
const graph = {section: {field_measurement: {source_id: 'left', seat_id: 'seat A'}, figure: {title: 'Renamed frequency chart', series: [
    {name: 'Baseline', x: [100, 200], y: [71.5, 73], visible: true},
    {name: 'Candidate', x: [100, 200], y: [72, null], visible: true},
    {name: 'Target', x: [100, 200], y: [75, 75], visible: true},
]}}};
context.addFieldDataInspector(wrap, graph);
const other = new Element('div');
context.addFieldDataInspector(other, {section: {figure: {title: 'left · seat A · calibrated sweeps', series: []}}});
assert.equal(other.children.length, 0);
const details = wrap.children[0];
assert.match(details.children[0].textContent, /left · seat A/);
details.open = true;
const label = details.children[1];
const slider = label.children[0];
// Tabbing into a newly opened inspector can precede the queued toggle event.
slider.events.focus();
const table = details.children[2];
const body = table.children[1];
assert.match(slider.attrs['aria-label'], /left · seat A/);
assert.equal(slider.attrs['aria-valuetext'], '100 hertz');
assert.equal(body.children[0].children[1].textContent, '71.5');
details.events.toggle();
slider.value = '1';
slider.events.input();
assert.equal(slider.attrs['aria-valuetext'], '200 hertz');
assert.equal(body.children[1].children[1].textContent, 'No value');
graph.section.figure.series[0].y[1] = 74.25;
graph.section.figure.series[2].visible = false;
graph.refreshFieldInspector();
assert.equal(body.children[0].children[1].textContent, '74.25');
assert.equal(body.children[2].children[1].textContent, 'Hidden');
console.log('Field figure keyboard data checks passed');
