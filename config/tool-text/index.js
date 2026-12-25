const labels = {
  read: {
    description: "Read a file or list a directory. Line numbers aren't file content.",
    path: "File or directory.",
    offset: "First line or entry (1-based).",
    limit: "Lines or entries (default and max 2000).",
  },
  shell: {
    description: "Run bash. Quote paths. Prefer read. Large output is truncated and saved.",
    command: "Bash command.",
    workdir: "Working directory, instead of cd.",
    timeout: "Milliseconds. Foreground waits 120000 (max 600000), then backgrounds; explicit background timeout stops it.",
    background: "Return now; completion notified. Don't poll or use &.",
  },
}

export default {
  id: "local.short-tools",
  async setup(ctx) {
    await ctx.session.hook("context", event => {
      if (event.agent !== "local") return
      for (const [name, {description, ...params}] of Object.entries(labels)) {
        const tool = event.tools[name]
        if (!tool) continue
        const input = structuredClone(tool.input)
        for (const [key, label] of Object.entries(params)) {
          const field = input.properties?.[key]
          if (field && typeof field === "object") field.description = label
        }
        event.tools[name] = {...tool, description, input}
      }
    }, {providerID: "local"})
  },
}
