"use client";

import React, { useEffect, useState } from "react";
import {
  Shield,
  Scale,
  FileText,
  Database,
  Search,
  Lock,
  LogOut,
  Send,
  AlertTriangle,
  Info,
  FolderLock,
  UserCheck,
} from "lucide-react";

const API_BASE = "http://localhost:8000";

interface DemoUser {
  username: string;
  display_name: string;
  role: string;
  matters: string[];
}

interface ActiveUser extends DemoUser {
  collections: string[];
}

interface SourceCitation {
  source_document: string;
  section_title: string;
  collection: string;
}

interface ChatMessage {
  id: string;
  sender: "user" | "bot";
  text: string;
  retrieval_type?: "hybrid_rag" | "sql_rag";
  access_status?: "ok" | "role_restricted" | "no_accessible_results";
  sources?: SourceCitation[];
}

const SAMPLE_PROMPTS = [
  "What is our standard limitation-of-liability position?",
  "Summarise the Project Falcon due diligence findings.",
  "What are the litigation settlement approval limits?",
  "How many Active contracts do we have and what is their total value?",
];

export default function CounselBotPage() {
  const [demoUsers, setDemoUsers] = useState<DemoUser[]>([]);
  const [token, setToken] = useState<string | null>(null);
  const [currentUser, setCurrentUser] = useState<ActiveUser | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [loginError, setLoginError] = useState("");

  // Load demo accounts for the login screen
  useEffect(() => {
    fetch(`${API_BASE}/demo-users`)
      .then((res) => res.json())
      .then((data) => setDemoUsers(data))
      .catch(() =>
        setLoginError("Cannot reach FastAPI backend on http://localhost:8000")
      );
  }, []);

  // One-click demo login + verify profile via GET /me
  const handleDemoLogin = async (username: string) => {
    setLoginError("");
    setLoading(true);
    try {
      const loginRes = await fetch(`${API_BASE}/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password: "demo@123" }),
      });
      if (!loginRes.ok) throw new Error("Login failed");
      const loginData = await loginRes.json();

      // Verify identity from server-side /me endpoint
      const meRes = await fetch(`${API_BASE}/me`, {
        headers: { Authorization: `Bearer ${loginData.access_token}` },
      });
      const meData = await meRes.json();

      setToken(loginData.access_token);
      setCurrentUser({
        username: meData.username,
        display_name: meData.display_name,
        role: meData.role,
        matters: meData.matters,
        collections: meData.collections,
      });
      setMessages([
        {
          id: "welcome",
          sender: "bot",
          text: `Welcome, ${meData.display_name} (${meData.role}). Ask a legal policy, contract, case, or portfolio question—responses are strictly scoped to your role and matter permissions.`,
          access_status: "ok",
        },
      ]);
    } catch (err: unknown) {
      setLoginError(err instanceof Error ? err.message : "Authentication error");
    } finally {
      setLoading(false);
    }
  };

  const handleLogout = () => {
    setToken(null);
    setCurrentUser(null);
    setMessages([]);
    setInput("");
  };

  // Send question only (identity derived strictly from JWT on server)
  const handleSend = async (questionText?: string) => {
    const q = (questionText ?? input).trim();
    if (!q || !token || loading) return;

    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      sender: "user",
      text: q,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ question: q }),
      });
      if (!res.ok) throw new Error(`Server error (${res.status})`);
      const data = await res.json();

      const botMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        sender: "bot",
        text: data.answer,
        retrieval_type: data.retrieval_type,
        access_status: data.access_status,
        sources: data.sources || [],
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err: unknown) {
      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          sender: "bot",
          text: `Request failed: ${
            err instanceof Error ? err.message : "Unknown error"
          }`,
          access_status: "no_accessible_results",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  // -------------------- LOGIN SCREEN --------------------
  if (!token || !currentUser) {
    return (
      <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col items-center justify-center p-6">
        <div className="max-w-4xl w-full space-y-6">
          <div className="text-center space-y-2">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-300 text-xs font-medium">
              <Scale className="w-4 h-4" /> Veridian Legal Hub
            </div>
            <h1 className="text-3xl font-bold tracking-tight">
              CounselBot Access Portal
            </h1>
            <p className="text-slate-400 text-sm max-w-xl mx-auto">
              Select a demo staff profile below. Retrieval permissions and
              ethical walls are enforced server-side via signed session tokens.
            </p>
          </div>

          {loginError && (
            <div className="p-3 rounded-lg bg-red-950/60 border border-red-700 text-red-200 text-sm text-center">
              {loginError}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {demoUsers.map((u) => (
              <button
                key={u.username}
                onClick={() => handleDemoLogin(u.username)}
                disabled={loading}
                className="text-left p-4 rounded-xl bg-slate-900 border border-slate-800 hover:border-indigo-500 hover:bg-slate-800/80 transition flex flex-col justify-between space-y-3"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-sm font-semibold text-indigo-300">
                      {u.username}
                    </span>
                    <UserCheck className="w-4 h-4 text-slate-500" />
                  </div>
                  <p className="text-xs text-slate-300 mt-0.5">
                    {u.display_name}
                  </p>
                </div>

                <div className="space-y-1.5 pt-2 border-t border-slate-800">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400">
                    Role:{" "}
                    <span className="text-slate-200 font-semibold">
                      {u.role}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {u.matters.length > 0 ? (
                      u.matters.map((m) => (
                        <span
                          key={m}
                          className="px-2 py-0.5 text-[11px] font-mono rounded bg-amber-500/15 text-amber-300 border border-amber-500/30"
                        >
                          {m === "*" ? "ALL MATTERS (*)" : m}
                        </span>
                      ))
                    ) : (
                      <span className="px-2 py-0.5 text-[11px] font-mono rounded bg-slate-800 text-slate-400">
                        No restricted matters
                      </span>
                    )}
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  // -------------------- CHAT WORKSPACE --------------------
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col md:flex-row">
      {/* Sidebar: Identity, Role, Collections, Ethical Walls */}
      <aside className="w-full md:w-80 bg-slate-900 border-b md:border-b-0 md:border-r border-slate-800 p-5 flex flex-col justify-between shrink-0">
        <div className="space-y-6">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-lg bg-indigo-600/20 border border-indigo-500/30 text-indigo-400">
              <Scale className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-bold text-base leading-tight">CounselBot</h2>
              <p className="text-xs text-slate-400">Veridian Legal Hub</p>
            </div>
          </div>

          {/* Active User Card */}
          <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800 space-y-3">
            <div>
              <p className="text-xs text-slate-400">Signed in as</p>
              <p className="font-mono text-sm font-semibold text-indigo-300">
                {currentUser.username}
              </p>
              <p className="text-xs text-slate-300">
                {currentUser.display_name}
              </p>
            </div>

            <div>
              <p className="text-[11px] uppercase tracking-wider text-slate-400 mb-1 flex items-center gap-1">
                <Shield className="w-3.5 h-3.5 text-emerald-400" /> Role
              </p>
              <span className="inline-block px-2.5 py-1 rounded-md text-xs font-mono bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                {currentUser.role}
              </span>
            </div>

            <div>
              <p className="text-[11px] uppercase tracking-wider text-slate-400 mb-1.5">
                Accessible Collections
              </p>
              <div className="flex flex-wrap gap-1.5">
                {currentUser.collections.map((col) => (
                  <span
                    key={col}
                    className="px-2 py-0.5 rounded text-xs font-mono bg-slate-800 text-slate-200 border border-slate-700"
                  >
                    {col}
                  </span>
                ))}
              </div>
            </div>

            <div>
              <p className="text-[11px] uppercase tracking-wider text-slate-400 mb-1.5 flex items-center gap-1">
                <FolderLock className="w-3.5 h-3.5 text-amber-400" /> Matter
                Clearances
              </p>
              <div className="flex flex-wrap gap-1.5">
                {currentUser.matters.length > 0 ? (
                  currentUser.matters.map((m) => (
                    <span
                      key={m}
                      className="px-2 py-0.5 rounded text-xs font-mono bg-amber-500/15 text-amber-300 border border-amber-500/30"
                    >
                      {m === "*" ? "ALL (*)" : m}
                    </span>
                  ))
                ) : (
                  <span className="text-xs text-slate-500 italic">
                    None (General / Non-matter only)
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Quick Test Prompts */}
          <div className="space-y-2">
            <p className="text-[11px] uppercase tracking-wider text-slate-400">
              Sample Test Queries
            </p>
            <div className="space-y-1.5">
              {SAMPLE_PROMPTS.map((sample) => (
                <button
                  key={sample}
                  onClick={() => handleSend(sample)}
                  disabled={loading}
                  className="w-full text-left text-xs p-2.5 rounded-lg bg-slate-800/60 hover:bg-slate-800 text-slate-300 border border-slate-800 transition"
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>
        </div>

        <button
          onClick={handleLogout}
          className="mt-6 w-full flex items-center justify-center gap-2 py-2 px-3 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium transition"
        >
          <LogOut className="w-4 h-4" /> Switch User / Logout
        </button>
      </aside>

      {/* Main Chat Area */}
      <main className="flex-1 flex flex-col max-h-screen">
        <div className="flex-1 overflow-y-auto p-6 space-y-5">
          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex ${
                msg.sender === "user" ? "justify-end" : "justify-start"
              }`}
            >
              <div
                className={`max-w-3xl rounded-2xl p-4 space-y-3 ${
                  msg.sender === "user"
                    ? "bg-indigo-600 text-white"
                    : msg.access_status === "role_restricted"
                    ? "bg-amber-950/50 border border-amber-600/50 text-amber-100"
                    : "bg-slate-900 border border-slate-800 text-slate-100"
                }`}
              >
                {/* Bot Metadata Header: Retrieval Type + Access Status */}
                {msg.sender === "bot" && msg.retrieval_type && (
                  <div className="flex flex-wrap items-center gap-2 text-[11px]">
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-mono bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
                      {msg.retrieval_type === "sql_rag" ? (
                        <>
                          <Database className="w-3 h-3" /> SQL RAG
                        </>
                      ) : (
                        <>
                          <Search className="w-3 h-3" /> Hybrid RAG
                        </>
                      )}
                    </span>

                    {msg.access_status === "role_restricted" && (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-mono bg-amber-500/20 text-amber-300 border border-amber-500/40">
                        <Lock className="w-3 h-3" /> Role Restricted
                      </span>
                    )}

                    {msg.access_status === "no_accessible_results" && (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-mono bg-slate-800 text-slate-300 border border-slate-700">
                        <Info className="w-3 h-3" /> No Authorised Match
                      </span>
                    )}
                  </div>
                )}

                {/* Message Body */}
                <div className="text-sm leading-relaxed whitespace-pre-wrap flex items-start gap-2">
                  {msg.access_status === "role_restricted" && (
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                  )}
                  <span>{msg.text}</span>
                </div>

                {/* Source Citations */}
                {msg.sources && msg.sources.length > 0 && (
                  <div className="pt-3 border-t border-slate-800 space-y-1.5">
                    <p className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                      Authorised Sources Cited
                    </p>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {msg.sources.map((src, i) => (
                        <div
                          key={`${src.source_document}-${i}`}
                          className="p-2 rounded-lg bg-slate-950/80 border border-slate-800 text-xs flex items-start gap-2"
                        >
                          <FileText className="w-3.5 h-3.5 text-indigo-400 shrink-0 mt-0.5" />
                          <div className="min-w-0">
                            <p className="font-medium text-slate-200 truncate">
                              {src.source_document}
                            </p>
                            <p className="text-[11px] text-slate-400 truncate">
                              {src.section_title} ({src.collection})
                            </p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="text-xs text-slate-400 animate-pulse">
              CounselBot is querying authorised sources...
            </div>
          )}
        </div>

        {/* Input Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="p-4 border-t border-slate-800 bg-slate-900/70"
        >
          <div className="max-w-3xl mx-auto flex gap-2">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={`Ask as ${currentUser.username} (${currentUser.role})...`}
              className="flex-1 rounded-xl bg-slate-950 border border-slate-700 px-4 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-sm font-medium inline-flex items-center gap-1.5 transition"
            >
              <Send className="w-4 h-4" /> Send
            </button>
          </div>
        </form>
      </main>
    </div>
  );
}