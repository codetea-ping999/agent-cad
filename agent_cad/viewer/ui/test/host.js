// Minimal MCP Apps host for the end-to-end test (tests/viewer_e2e.mjs). Like a chat host
// it connects to the MCP server over streamable HTTP, calls a tool, reads the tool's
// ui:// resource, renders it in a sandboxed iframe and bridges it with AppBridge, which
// proxies the viewer's tools/call to the server and records context updates.
import { AppBridge, PostMessageTransport } from "@modelcontextprotocol/ext-apps/app-bridge";
import { Client, StreamableHTTPClientTransport } from "@modelcontextprotocol/client";

window.hostLog = { modelContext: [], messages: [] };
window.runTool = async (url, name, args) => {
  const client = new Client({ name: "test-host", version: "0" }, {
    capabilities: { extensions: { "io.modelcontextprotocol/ui": { mimeTypes: ["text/html;profile=mcp-app"] } } } });
  await client.connect(new StreamableHTTPClientTransport(new URL(url)));
  const tools = (await client.listTools()).tools;
  const uri = tools.find((t) => t.name === name)._meta.ui.resourceUri;
  const result = await client.callTool({ name, arguments: args });
  const html = (await client.readResource({ uri })).contents[0].text;
  const iframe = document.createElement("iframe");
  iframe.style.cssText = "width:900px;height:580px;border:0";
  iframe.sandbox = "allow-scripts";
  document.body.appendChild(iframe);
  const bridge = new AppBridge(client, { name: "test-host", version: "0" },
    { serverTools: {}, updateModelContext: { text: {} }, logging: {} });
  bridge.onupdatemodelcontext = async (p) => { window.hostLog.modelContext.push(p); return {}; };
  bridge.onmessage = async (p) => { window.hostLog.messages.push(p); return {}; };
  const ready = new Promise((r) => { bridge.oninitialized = r; });
  iframe.srcdoc = html;
  await new Promise((r) => (iframe.onload = r));
  await bridge.connect(new PostMessageTransport(iframe.contentWindow, iframe.contentWindow));
  await ready;
  await bridge.sendToolResult(result);
  window.bridge = bridge;
  return { text: result.content[0].text.slice(0, 300), structured: result.structuredContent, tools: tools.map((t) => [t.name, t._meta?.ui?.visibility ?? null]) };
};
