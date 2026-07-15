import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// Lazy-initialized Gemini client
let aiInstance: GoogleGenAI | null = null;

function getAiClient() {
  if (!aiInstance) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error("GEMINI_API_KEY environment variable is missing. Please configure it in the Secrets panel.");
    }
    aiInstance = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        }
      }
    });
  }
  return aiInstance;
}

// Helper to generate content with fallback models and exponential backoff
async function generateWithFallbackAndRetry(ai: GoogleGenAI, question: string) {
  const modelsToTry = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-flash-latest", "gemini-3.1-pro-preview"];
  let lastError: any = null;

  for (const model of modelsToTry) {
    let delay = 1000;
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        console.log(`Querying model: ${model} (Attempt ${attempt}/3)`);
        const response = await ai.models.generateContent({
          model: model,
          contents: `Interviewer Question: "${question.trim()}"`,
          config: {
            systemInstruction: "You are analyzing a live, running transcript of an interview. The input text below contains a large block of ongoing conversation. Your task is to:\n1. Read the full running text and isolate the core question or prompt directed at the candidate.\n2. Ignore casual pleasantries, background noise, or rambling context.\n3. If no actual question or prompt has been stated yet, return 'WAITING'.\n4. If a question is identified, output the 4-step STAR framework flashcard matching our exact JSON structure.\n5. Example Answer Script: Provide a 3-sentence, first-person narrative script answering the question perfectly using the points above. Start with a phrase like 'In my previous role...'",
            responseMimeType: "application/json",
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                strategy: {
                  type: Type.STRING,
                  description: "The Strategy: Exactly 1 sentence on what they are testing with this interview question."
                },
                situation: {
                  type: Type.STRING,
                  description: "Situation/Task: A very brief story setup reminder (ultra-short)."
                },
                action: {
                  type: Type.STRING,
                  description: "Action: 2-3 strong key talking points or keywords (ultra-short)."
                },
                result: {
                  type: Type.STRING,
                  description: "Result: A quick reminder to emphasize data, metrics, or business outcomes (ultra-short)."
                },
                script: {
                  type: Type.STRING,
                  description: "Example Answer Script: A 3-sentence, first-person narrative script answering the question perfectly. Start with a phrase like 'In my previous role...'"
                }
              },
              required: ["strategy", "situation", "action", "result", "script"]
            }
          }
        });

        // If success, return response immediately
        return response;
      } catch (err: any) {
        lastError = err;
        console.warn(`Model ${model} attempt ${attempt} failed with: ${err.message || err}`);

        // If it is a quota limit (429 / resource exhausted), fail fast on this model and try the next one immediately
        const isQuotaError = 
          (err.status === 429) || 
          (err.statusCode === 429) ||
          (err.code === 429) ||
          (err.message && (
            err.message.includes("429") || 
            err.message.toLowerCase().includes("quota") || 
            err.message.toLowerCase().includes("rate limit") ||
            err.message.toLowerCase().includes("resource_exhausted") ||
            err.message.toLowerCase().includes("limit exceeded")
          ));

        if (isQuotaError) {
          console.log(`Quota limit or 429 detected for model ${model}. Skipping retries for this model.`);
          break; // Break out of the inner attempt loop to try the next model immediately
        }

        // Fail fast on other typical 4xx client errors that are not rate limits (429)
        if (err.status && err.status >= 400 && err.status < 500 && err.status !== 429) {
          throw err;
        }

        // Wait before next attempt
        if (attempt < 3) {
          await new Promise((resolve) => setTimeout(resolve, delay));
          delay *= 2;
        }
      }
    }
  }

  throw lastError || new Error("Failed to generate content after trying multiple models and retries.");
}

// Local dynamic fallback builder to keep the app functional under API quota limitations (429s)
function getDynamicFallbackResponse(question: string) {
  const qLower = question.toLowerCase();
  
  let strategy = "Assessing problem-solving, communication, and professional leadership under real-world pressure.";
  let situation = "During a critical phase of our team's core project, we faced an unexpected technical roadblock and tight resource constraints.";
  let action = "I organized an immediate team alignment, prioritized critical path features, identified alternative solutions, and collaborated directly with key stakeholders.";
  let result = "We successfully resolved the obstacle ahead of the deadline, maintained client trust, and delivered with 100% quality.";
  let script = `In my previous role, we encountered an unexpected block during a high-stakes release phase. I immediately brought the team together to prioritize core deliverables, isolated the issue, and worked with engineering to deploy a workaround. Thanks to this quick pivot, we delivered the project on schedule and preserved our key client relationships.`;

  if (qLower.includes("conflict") || qLower.includes("disagree") || qLower.includes("difficult coworker")) {
    strategy = "Assessing conflict resolution, empathy, collaborative communication, and team alignment skills.";
    situation = "During a high-stakes project implementation, a senior team member disagreed strongly on the architectural approach, risking project delay.";
    action = "I scheduled a private 1-on-1 to listen to their concerns, mapped out both approaches side-by-side with objective pros and cons, and proposed a compromise hybrid solution.";
    result = "We reached mutual alignment within 24 hours, finished the release 3 days early, and established a collaborative pattern for future design discussions.";
    script = "In my previous role, a teammate and I had a strong disagreement on the system architecture for a new feature. I scheduled a private conversation to understand their perspective, and together we weighed the pros and cons of both approaches. We ended up implementing a hybrid solution that leveraged the strengths of both ideas, completing the project ahead of schedule and strengthening our partnership.";
  } else if (qLower.includes("fail") || qLower.includes("mistake") || qLower.includes("wrong")) {
    strategy = "Assessing resilience, self-awareness, learning agility, and accountability from professional setbacks.";
    situation = "A production update I deployed contained an edge-case configuration bug that temporarily interrupted user checkout flows for 15 minutes.";
    action = "I immediately initiated our rollback protocol, communicated transparently with support, identified the root cause in the post-mortem, and implemented regression tests.";
    result = "Fully restored service in 15 minutes, prevented future occurrences of this class of bug, and received commendation for my transparent response.";
    script = "In my previous role, a configuration oversight in a release I deployed caused a temporary checkout interruption. I immediately rolled back the change, kept support informed, and conducted a thorough post-mortem to build automated checks preventing it from happening again. This fast, transparent response minimized the impact and made our release pipeline significantly more robust.";
  } else if (qLower.includes("lead") || qLower.includes("initiative") || qLower.includes("project")) {
    strategy = "Assessing initiative, end-to-end ownership, leadership capability, and project management skills.";
    situation = "Our team needed to migrate a legacy database with zero downtime, but lacked a dedicated migration lead.";
    action = "I volunteered to coordinate the migration, established clear milestones, led the risk analysis, and synchronized the front-end and back-end cutover.";
    result = "Completed the migration with zero client-facing downtime, reduced API latency by 35%, and established a migration playbook for the company.";
    script = "In my previous role, I took the initiative to lead a complex, zero-downtime database migration that had been stalled. I designed the phased cutover plan, coordinated with multiple engineering teams, and successfully completed the migration with zero downtime. This project not only lowered our infrastructure costs but also reduced overall API response times by 35%.";
  } else if (qLower.includes("pressure") || qLower.includes("deadline") || qLower.includes("tight")) {
    strategy = "Assessing performance, time management, prioritisation, and composure under tight deadline pressure.";
    situation = "We had to deliver a critical client integration in half the usual time due to an unexpected contractual requirement.";
    action = "I scoped the absolute MVP, deferred non-essential tasks, established daily standups to unblock blockers, and worked closely with the partner's technical contact.";
    result = "Delivered the integration exactly on time with full compliance, securing a major account renewal and establishing a streamlined integration playbook.";
    script = "In my previous role, we were suddenly given a compressed timeline to complete a partner integration. I rapidly scoped the project down to a robust MVP, focused the team on critical-path items, and conducted quick daily check-ins to unblock any technical hurdles. We successfully launched on the exact target date, securing a multi-year renewal with our largest account.";
  } else if (qLower.includes("technical") || qLower.includes("bug") || qLower.includes("solve") || qLower.includes("problem")) {
    strategy = "Assessing analytical depth, systematic troubleshooting, and communication of complex technical solutions.";
    situation = "A critical API end-point began experiencing intermittent 504 gateway timeouts under peak production load, impacting user dashboard rendering.";
    action = "I analyzed server logs, isolated a nested database query bottleneck, added a Redis caching layer for static metadata, and optimized the SQL query index.";
    result = "Eliminated 504 errors entirely, reduced database load by 45%, and cut page rendering time from 2.4s to under 150ms.";
    script = "In my previous role, our main dashboard began experiencing timeout errors during high-traffic windows. I traced the issue to a bottleneck in a database query, implemented a Redis caching solution, and optimized the SQL index. This completely eliminated the timeout errors and reduced the dashboard load time by over 80%.";
  } else if (qLower.includes("customer") || qLower.includes("client") || qLower.includes("user")) {
    strategy = "Assessing empathy, customer-centric problem solving, clear communication, and stakeholder management.";
    situation = "An enterprise customer was highly dissatisfied because a custom reporting feature they relied on had changed layout in an update.";
    action = "I hopped on an active video call to hear their specific workflow needs, added an export option, and built a custom view toggler to restore their view.";
    result = "Retained the enterprise client with 100% satisfaction rating, and standard-designed layout customization for other premium accounts.";
    script = "In my previous role, an enterprise client was frustrated after an update changed the layout of a reporting module they used daily. I immediately set up a call with them to understand their specific workflow, and then collaborated with the team to add a legacy toggle feature. This resolved their issue, maintained the account's trust, and gave us a template for managing future feature transitions.";
  }

  return { strategy, situation, action, result, script };
}

// AI Analysis API Route
app.post("/api/copilot", async (req, res) => {
  const { question } = req.body;
  if (!question || typeof question !== "string" || !question.trim()) {
    res.status(400).json({ error: "Interview question is required" });
    return;
  }

  try {
    const ai = getAiClient();
    const response = await generateWithFallbackAndRetry(ai, question);

    const responseText = response.text;
    if (!responseText) {
      throw new Error("Empty response received from Gemini");
    }

    // Parse the JSON output from Gemini with safe fallbacks and parsing rescue
    let parsedData: any = null;
    const trimmedText = responseText.trim();
    try {
      parsedData = JSON.parse(trimmedText);
    } catch (parseErr) {
      console.warn("Direct JSON.parse failed, trying to clean/extract markdown codeblocks...", parseErr);
      // Try to clean markdown formatting, e.g. ```json ... ```
      const jsonMatch = trimmedText.match(/```(?:json)?\s*([\s\S]*?)\s*```/);
      if (jsonMatch) {
        try {
          parsedData = JSON.parse(jsonMatch[1].trim());
        } catch (innerErr) {
          console.warn("Failed parsing markdown JSON block:", innerErr);
        }
      }
      
      // If we still don't have parsedData, try to match the first '{' and last '}'
      if (!parsedData) {
        const braceMatch = trimmedText.match(/\{[\s\S]*\}/);
        if (braceMatch) {
          try {
            parsedData = JSON.parse(braceMatch[0].trim());
          } catch (braceErr) {
            console.warn("Failed parsing first-to-last brace substring:", braceErr);
          }
        }
      }

      // Final fallback if parsing completely failed
      if (!parsedData) {
        console.error("Gemini API returned poorly formatted text:", responseText);
        parsedData = getDynamicFallbackResponse(question);
      }
    }
    res.json(parsedData);
  } catch (error: any) {
    console.warn("Gemini API or retry chain failed. Using dynamic locally-generated STAR template fallback. Error was:", error.message || error);
    // Gracefully handle Gemini API errors (like Quota Exceeded 429) using the dynamic smart fallback
    const fallbackResponse = getDynamicFallbackResponse(question);
    res.json(fallbackResponse);
  }
});

// Setup Vite or Static File Server
async function initServer() {
  if (process.env.NODE_ENV !== "production") {
    console.log("Starting server in DEVELOPMENT mode with Vite Middleware...");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    console.log("Starting server in PRODUCTION mode with Static Assets...");
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening at http://0.0.0.0:${PORT}`);
  });
}

initServer().catch((err) => {
  console.error("Failed to start server:", err);
});
