import React, { useState } from "react";
import axios from "axios";

function CircularProgress({ value, label, color, size = 120 }) {
  const radius = 48;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (value / 100) * circumference;
  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
      <svg width={size} height={size} viewBox="0 0 120 120">
        <circle cx="60" cy="60" r={radius} fill="none" stroke="#2a2a3e" strokeWidth="10" />
        <circle cx="60" cy="60" r={radius} fill="none" stroke={color} strokeWidth="10"
          strokeDasharray={circumference} strokeDashoffset={offset} strokeLinecap="round"
          transform="rotate(-90 60 60)" style={{ transition: "stroke-dashoffset 1s ease" }} />
        <text x="60" y="55" textAnchor="middle" fill="#fff" fontSize="20" fontWeight="bold" fontFamily="'Sora',sans-serif">{value}%</text>
        <text x="60" y="74" textAnchor="middle" fill="#aaa" fontSize="10" fontFamily="'Sora',sans-serif">{label}</text>
      </svg>
    </div>
  );
}

function ScoreBar({ label, score, max, color }) {
  const pct = Math.round((score / max) * 100);
  return (
    <div style={{ marginBottom: "12px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "4px" }}>
        <span style={{ fontSize: "13px", color: "#ccc" }}>{label}</span>
        <span style={{ fontSize: "13px", color: "#fff", fontWeight: "600" }}>{score}/{max}</span>
      </div>
      <div style={{ background: "#2a2a3e", borderRadius: "8px", height: "8px", overflow: "hidden" }}>
        <div style={{ width: `${pct}%`, height: "100%", borderRadius: "8px", background: color, transition: "width 1s ease" }} />
      </div>
    </div>
  );
}

function Pill({ text, color, bg }) {
  return (
    <span style={{ display: "inline-block", padding: "4px 12px", borderRadius: "20px",
      background: bg, color: color, fontSize: "13px", fontWeight: "600", margin: "4px" }}>
      {text}
    </span>
  );
}

export default function App() {
  const [file, setFile] = useState(null);
  const [resumeText, setResumeText] = useState("");
  const [role, setRole] = useState("Software Engineer");
  const [mlPredicted, setMlPredicted] = useState(null);
  const [mlConfidence, setMlConfidence] = useState(null);
  const [mlAllScores, setMlAllScores] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploaded, setUploaded] = useState(false);
  const [step, setStep] = useState(1);

  const roles = ["Software Engineer","Data Analyst","Frontend Developer","Backend Developer","Machine Learning Engineer","DevOps Engineer"];
  const resultColor = (r) => r === "FIT" ? "#22c55e" : r === "PARTIALLY FIT" ? "#f59e0b" : "#ef4444";

  const uploadResume = async () => {
    if (!file) { setError("Select a PDF file first."); return; }
    const formData = new FormData();
    formData.append("resume", file);
    try {
      setLoading(true); setError(""); setUploaded(false);
      const res = await axios.post("http://127.0.0.1:5000/upload", formData,
        { headers: { "Content-Type": "multipart/form-data" } });
      if (res.data.resume_text) {
        setResumeText(res.data.resume_text);
        setUploaded(true);
        setStep(2);
        // ML Predict — resume upload chesagane predict cheyyadam
        try {
          const mlRes = await axios.post("http://127.0.0.1:5000/predict-role", {
            resume_text: res.data.resume_text
          });
          if (mlRes.data.predicted_role) {
            setMlPredicted(mlRes.data.predicted_role);
            setMlConfidence(mlRes.data.confidence);
            setMlAllScores(mlRes.data.all_scores);
            setRole(mlRes.data.predicted_role);
          }
        } catch (e) {
          console.log("ML prediction failed", e);
        }
      } else {
        setError("Could not read resume text.");
      }
    } catch (err) {
      setUploaded(false);
      setError(err.response?.data?.error || "Upload failed. Is Flask running on port 5000?");
    } finally { setLoading(false); }
  };

  const analyzeResume = async () => {
    if (!uploaded || !resumeText) { setError("Upload resume first."); return; }
    try {
      setLoading(true); setError(""); setResult(null);
      const res = await axios.post("http://127.0.0.1:5000/analyze", { resume_text: resumeText, role });
      setResult(res.data); setStep(3);
    } catch (err) {
      setError(err.response?.data?.error || "Analysis failed.");
    } finally { setLoading(false); }
  };

  const S = {
    page: { minHeight: "100vh", background: "#0f0f1a", fontFamily: "'Sora','Segoe UI',sans-serif", color: "#fff", padding: "0 0 60px" },
    header: { background: "linear-gradient(135deg,#1a1a2e,#16213e)", padding: "28px 40px", borderBottom: "1px solid #2a2a3e", display: "flex", alignItems: "center", gap: "16px" },
    logo: { width: "44px", height: "44px", borderRadius: "12px", background: "linear-gradient(135deg,#6366f1,#8b5cf6)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "22px" },
    container: { maxWidth: "860px", margin: "40px auto", padding: "0 24px" },
    card: { background: "#1a1a2e", border: "1px solid #2a2a3e", borderRadius: "16px", padding: "28px", marginBottom: "20px" },
    label: { fontSize: "13px", fontWeight: "700", letterSpacing: "1.5px", color: "#6366f1", textTransform: "uppercase", marginBottom: "16px" },
    btn: (dis, color="#6366f1") => ({ background: dis ? "#2a2a3e" : `linear-gradient(135deg,${color},${color}cc)`, color: dis ? "#555" : "#fff", border: "none", borderRadius: "10px", padding: "12px 28px", fontSize: "15px", fontWeight: "700", cursor: dis ? "not-allowed" : "pointer" }),
    select: { background: "#0f0f1a", border: "1px solid #2a2a3e", color: "#fff", borderRadius: "10px", padding: "11px 16px", fontSize: "14px", width: "100%", outline: "none", cursor: "pointer" },
    stepBadge: (a) => ({ width: "32px", height: "32px", borderRadius: "50%", background: a ? "#6366f1" : "#2a2a3e", color: a ? "#fff" : "#555", display: "flex", alignItems: "center", justifyContent: "center", fontWeight: "800", fontSize: "14px", flexShrink: 0 }),
  };

  return (
    <div style={S.page}>
      <style>{`@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&display=swap'); *{box-sizing:border-box;} select option{background:#1a1a2e;}`}</style>

      <div style={S.header}>
        <div style={S.logo}>🎯</div>
        <div>
          <div style={{ fontSize: "24px", fontWeight: "800" }}>HireFit AI</div>
          <div style={{ fontSize: "13px", color: "#888" }}>Resume Analyzer · ATS Score · Role Match</div>
        </div>
      </div>

      <div style={S.container}>

        {/* Step 1 */}
        <div style={S.card}>
          <div style={{ display: "flex", alignItems: "center", gap: "12px", marginBottom: "20px" }}>
            <div style={S.stepBadge(step >= 1)}>1</div>
            <div style={S.label}>Upload Resume</div>
          </div>
          <div style={{ display: "flex", gap: "12px", alignItems: "center", flexWrap: "wrap" }}>
            <div style={{ flex: 1, minWidth: "200px" }}>
              <input type="file" accept=".pdf" id="fileInput" style={{ display: "none" }}
                onChange={(e) => {
                  setFile(e.target.files[0]);
                  setUploaded(false); setResumeText(""); setResult(null);
                  setError(""); setStep(1); setMlPredicted(null);
                  setMlConfidence(null); setMlAllScores(null);
                }} />
              <label htmlFor="fileInput" style={{ background: "#0f0f1a", border: "1px solid #2a2a3e", color: file ? "#a5b4fc" : "#555", borderRadius: "10px", padding: "11px 16px", fontSize: "14px", width: "100%", display: "block", cursor: "pointer" }}>
                {file ? `📄 ${file.name}` : "📎 Click to select PDF resume..."}
              </label>
            </div>
            <button onClick={uploadResume} disabled={loading || !file} style={S.btn(loading || !file)}>
              {loading && step === 1 ? "⏳ Uploading..." : "Upload"}
            </button>
          </div>
          {uploaded && (
            <div style={{ marginTop: "14px", display: "flex", alignItems: "center", gap: "8px", background: "#0d2818", border: "1px solid #22c55e33", borderRadius: "10px", padding: "10px 14px" }}>
              <span>✅</span>
              <span style={{ color: "#22c55e", fontSize: "14px", fontWeight: "600" }}>Resume uploaded! Ready to analyze.</span>
            </div>
          )}
        </div>

        {/* Step 2 */}
        <div style={{ ...S.card, opacity: uploaded ? 1 : 0.5 }}>
          <div style={{ display: "flex", alignItems: "center", gap: "12px", marginBottom: "20px" }}>
            <div style={S.stepBadge(step >= 2)}>2</div>
            <div style={S.label}>Select Job Role & Analyze</div>
          </div>
          <div style={{ display: "flex", gap: "12px", alignItems: "center", flexWrap: "wrap" }}>
            <select value={role} onChange={(e) => setRole(e.target.value)} style={{ ...S.select, flex: 1, minWidth: "200px" }}>
              {roles.map(r => <option key={r} value={r}>{r}</option>)}
            </select>
            <button onClick={analyzeResume} disabled={loading || !uploaded} style={S.btn(loading || !uploaded, "#8b5cf6")}>
              {loading && step >= 2 ? "⏳ Analyzing..." : "🔍 Analyze Resume"}
            </button>
          </div>

          {/* ML Predicted Role — resume upload chesagane vastuindi */}
          {mlPredicted && (
            <div style={{ marginTop: "16px" }}>
              <div style={{ background: "#0d2818", border: "1px solid #22c55e44", borderRadius: "10px", padding: "14px 16px", marginBottom: "12px" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "4px" }}>
                  <span style={{ fontSize: "22px" }}>🤖</span>
                  <div>
                    <div style={{ color: "#22c55e", fontSize: "15px", fontWeight: "800" }}>
                      ML Predicted Role: {mlPredicted}
                    </div>
                    <div style={{ color: "#aaa", fontSize: "12px", marginTop: "2px" }}>
                      Confidence: {mlConfidence}% · Auto selected above
                    </div>
                  </div>
                </div>
              </div>

              {mlAllScores && (
                <div style={{ background: "#0f0f1a", border: "1px solid #2a2a3e", borderRadius: "10px", padding: "16px" }}>
                  <div style={{ fontSize: "12px", color: "#6366f1", fontWeight: "700", marginBottom: "12px", letterSpacing: "1px" }}>
                    📊 ML ROLE MATCH SCORES
                  </div>
                  {Object.entries(mlAllScores).map(([r, score]) => (
                    <div key={r} style={{ marginBottom: "10px" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "4px" }}>
                        <span style={{ fontSize: "13px", color: r === mlPredicted ? "#22c55e" : "#aaa", fontWeight: r === mlPredicted ? "700" : "400" }}>
                          {r === mlPredicted ? "🏆 " : ""}{r}
                        </span>
                        <span style={{ fontSize: "13px", color: "#fff", fontWeight: "600" }}>{score}%</span>
                      </div>
                      <div style={{ background: "#2a2a3e", borderRadius: "6px", height: "6px" }}>
                        <div style={{ width: `${score}%`, height: "100%", borderRadius: "6px", background: r === mlPredicted ? "#22c55e" : "#6366f1", transition: "width 1s ease" }} />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {error && (
          <div style={{ background: "#2d0a0a", border: "1px solid #ef444433", borderRadius: "10px", padding: "14px 18px", marginBottom: "16px", color: "#ef4444", fontSize: "14px", fontWeight: "600" }}>
            {error}
          </div>
        )}

        {result && (
          <>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "16px", marginBottom: "20px" }}>
              <div style={{ ...S.card, display: "flex", flexDirection: "column", alignItems: "center", gap: "12px" }}>
                <div style={S.label}>Fit Score</div>
                <CircularProgress value={result.fit_percentage} label="Fit" color={resultColor(result.result)} />
                <div style={{ background: resultColor(result.result) + "22", border: `1px solid ${resultColor(result.result)}44`, borderRadius: "20px", padding: "6px 20px", color: resultColor(result.result), fontWeight: "800", fontSize: "16px" }}>
                  {result.result}
                </div>
                <p style={{ color: "#aaa", fontSize: "13px", textAlign: "center", margin: 0 }}>{result.result_message}</p>
              </div>
              <div style={{ ...S.card, display: "flex", flexDirection: "column", alignItems: "center", gap: "12px" }}>
                <div style={S.label}>ATS Score</div>
                <CircularProgress value={result.ats_score} label="ATS" color="#6366f1" />
                <div style={{ width: "100%" }}>
                  {Object.entries(result.ats_breakdown || {}).map(([key, val]) => (
                    <ScoreBar key={key} label={key} score={val.score} max={val.max}
                      color={val.score/val.max >= 0.7 ? "#22c55e" : val.score/val.max >= 0.4 ? "#f59e0b" : "#ef4444"} />
                  ))}
                </div>
              </div>
            </div>

            <div style={S.card}>
              <div style={S.label}>Skills Analysis</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px" }}>
                <div>
                  <div style={{ fontSize: "13px", color: "#22c55e", fontWeight: "700", marginBottom: "10px" }}>✅ Matched Core Skills</div>
                  {result.matched_skills?.length > 0 ? result.matched_skills.map(s => <Pill key={s} text={s} color="#22c55e" bg="#0d2818" />) : <span style={{ color: "#555", fontSize: "13px" }}>None matched</span>}
                </div>
                <div>
                  <div style={{ fontSize: "13px", color: "#ef4444", fontWeight: "700", marginBottom: "10px" }}>❌ Missing Core Skills</div>
                  {result.missing_skills?.length > 0 ? result.missing_skills.map(s => <Pill key={s} text={s} color="#ef4444" bg="#2d0a0a" />) : <span style={{ color: "#22c55e", fontSize: "13px" }}>All matched! 🎉</span>}
                </div>
                <div>
                  <div style={{ fontSize: "13px", color: "#6366f1", fontWeight: "700", marginBottom: "10px" }}>⭐ Bonus Skills Found</div>
                  {result.bonus_matched?.length > 0 ? result.bonus_matched.map(s => <Pill key={s} text={s} color="#a5b4fc" bg="#1e1b4b" />) : <span style={{ color: "#555", fontSize: "13px" }}>None found</span>}
                </div>
                <div>
                  <div style={{ fontSize: "13px", color: "#f59e0b", fontWeight: "700", marginBottom: "10px" }}>📚 Bonus Skills to Learn</div>
                  {result.bonus_missing?.slice(0, 5).map(s => <Pill key={s} text={s} color="#f59e0b" bg="#2d1a00" />)}
                </div>
              </div>
            </div>

            <div style={S.card}>
              <div style={S.label}>🏅 Certifications</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px" }}>
                <div>
                  <div style={{ fontSize: "13px", color: "#22c55e", fontWeight: "700", marginBottom: "10px" }}>✅ Found in Your Resume</div>
                  {result.certifications_found?.length > 0
                    ? result.certifications_found.map((c, i) => (
                        <div key={i} style={{ padding: "8px 12px", background: "#0d2818", border: "1px solid #22c55e33", borderRadius: "8px", marginBottom: "8px", fontSize: "13px", color: "#22c55e" }}>🏅 {c}</div>
                      ))
                    : <span style={{ color: "#555", fontSize: "13px" }}>No certifications detected.</span>}
                </div>
                <div>
                  <div style={{ fontSize: "13px", color: "#f59e0b", fontWeight: "700", marginBottom: "10px" }}>🎯 Recommended Certifications</div>
                  {result.certifications_todo?.map((c, i) => (
                    <div key={i} style={{ padding: "8px 12px", background: "#2d1a00", border: "1px solid #f59e0b33", borderRadius: "8px", marginBottom: "8px", fontSize: "13px", color: "#f59e0b" }}>🎯 {c}</div>
                  ))}
                </div>
              </div>
            </div>

            <div style={S.card}>
              <div style={S.label}>🚀 Projects</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px" }}>
                <div>
                  <div style={{ fontSize: "13px", color: "#22c55e", fontWeight: "700", marginBottom: "12px" }}>✅ Detected in Your Resume</div>
                  {result.resume_projects_found?.length > 0
                    ? result.resume_projects_found.map((p, i) => (
                        <div key={i} style={{ padding: "8px 12px", background: "#0d2818", border: "1px solid #22c55e33", borderRadius: "8px", marginBottom: "8px", fontSize: "13px", color: "#22c55e" }}>✅ {p}</div>
                      ))
                    : <span style={{ color: "#555", fontSize: "13px" }}>No projects detected.</span>}
                </div>
                <div>
                  <div style={{ fontSize: "13px", color: "#6366f1", fontWeight: "700", marginBottom: "12px" }}>💡 Suggested for {result.role}</div>
                  {result.suggested_projects?.map((proj, i) => (
                    <div key={i} style={{ display: "flex", alignItems: "center", gap: "10px", padding: "8px 12px", background: "#0f0f1a", border: "1px solid #2a2a3e", borderRadius: "8px", marginBottom: "8px" }}>
                      <div style={{ width: "22px", height: "22px", borderRadius: "6px", background: "linear-gradient(135deg,#6366f1,#8b5cf6)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "11px", fontWeight: "800", color: "#fff", flexShrink: 0 }}>{i + 1}</div>
                      <span style={{ fontSize: "13px", color: "#ddd" }}>{proj}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {result.suggestions?.length > 0 && (
              <div style={S.card}>
                <div style={S.label}>💡 Resume Improvement Tips</div>
                {result.suggestions.map((s, i) => (
                  <div key={i} style={{ display: "flex", gap: "10px", padding: "10px 0", borderBottom: i < result.suggestions.length - 1 ? "1px solid #2a2a3e" : "none" }}>
                    <span style={{ color: "#6366f1" }}>→</span>
                    <span style={{ fontSize: "14px", color: "#ccc" }}>{s}</span>
                  </div>
                ))}
              </div>
            )}

            <div style={{ textAlign: "center", marginTop: "10px" }}>
              <button onClick={() => { setResult(null); setStep(2); }} style={{ ...S.btn(false, "#374151"), fontSize: "13px", padding: "10px 24px" }}>
                🔄 Analyze with different role
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}