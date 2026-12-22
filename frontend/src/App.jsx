import { useState, useRef, useEffect } from "react";
import "./index.css";

function App() {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]); // stores chat history
  const [isLoading, setIsLoading] = useState(false);
  const [expandedAnswers, setExpandedAnswers] = useState(new Set()); // track which answers are expanded
  const bottomRef = useRef(null);

  // Auto-scroll to the latest message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  const toggleExpanded = (messageIndex) => {
    setExpandedAnswers(prev => {
      const newSet = new Set(prev);
      if (newSet.has(messageIndex)) {
        newSet.delete(messageIndex);
      } else {
        newSet.add(messageIndex);
      }
      return newSet;
    });
  };

  const renderBotMessage = (message, index) => {
    const { data } = message;
    const isExpanded = expandedAnswers.has(index);
    const answerPreview = data.answer.length > 300 ? data.answer.substring(0, 300) + "..." : data.answer;

    return (
      <div className="space-y-4">
        {/* Answer Section */}
        <div>
          <h4 className="font-semibold text-gray-800 mb-2">Answer:</h4>
          <div className="text-gray-700 leading-relaxed">
            {isExpanded ? data.answer : answerPreview}
          </div>
          {data.answer.length > 300 && (
            <button
              onClick={() => toggleExpanded(index)}
              className="mt-2 text-blue-600 hover:text-blue-800 text-sm font-medium"
            >
              {isExpanded ? "See less" : "See more"}
            </button>
          )}
        </div>

        {/* Sources Section */}
        {data.sources && data.sources.length > 0 && (
          <div>
            <h4 className="font-semibold text-gray-800 mb-2">Sources:</h4>
            <ul className="list-disc list-inside space-y-1">
              {data.sources.map((source, sourceIndex) => (
                <li key={sourceIndex} className="text-gray-600 text-sm">
                  {source}
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Timing Section */}
        {data.timing && (
          <div>
            <h4 className="font-semibold text-gray-800 mb-2">Performance:</h4>
            <div className="grid grid-cols-3 gap-4 text-sm">
              <div className="bg-gray-50 p-2 rounded">
                <div className="text-gray-600">Retrieval</div>
                <div className="font-mono">{data.timing.retrieval_seconds.toFixed(2)}s</div>
              </div>
              <div className="bg-gray-50 p-2 rounded">
                <div className="text-gray-600">Generation</div>
                <div className="font-mono">{data.timing.generation_seconds.toFixed(2)}s</div>
              </div>
              <div className="bg-gray-50 p-2 rounded">
                <div className="text-gray-600">Total</div>
                <div className="font-mono">{data.timing.total_seconds.toFixed(2)}s</div>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  };

  const sendQuery = async () => {
    if (!question.trim()) return;

    const userMessage = { role: "user", text: question };
    setMessages(prev => [...prev, userMessage]);
    setQuestion(""); // clear input
    setIsLoading(true);

    try {
      const res = await fetch(import.meta.env.VITE_BACKEND_API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: userMessage.text })
      });

      const data = await res.json();
      const botMessage = { role: "bot", data: data };
      setMessages(prev => [...prev, botMessage]);

    } catch (err) {
      setMessages(prev => [...prev, { role: "bot", text: "Error: " + err.message }]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen from-blue-50 via-white to-purple-50">
      <div className="container mx-auto px-4 py-8 max-w-4xl">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold">
            An AI-Driven Web Content Retrieval and Summarization System using RAG
          </h1>
          <p className="pt-4 text-gray-600 text-lg">
            Ask questions about articles from Wikipedia and The Guardian
          </p>
        </div>

        {/* Chat Card */}
        <div className="bg-white rounded-2xl shadow-xl border border-gray-100 overflow-hidden flex flex-col h-130">

          {/* Chat Messages */}
          <div className="flex-1 overflow-y-auto p-6 space-y-4 bg-gray-50">
            {messages.length === 0 && !isLoading && (
              <div className="text-center text-gray-400 mt-20 italic">
                Start a conversation
              </div>
            )}

            {messages.map((msg, index) => (
              <div key={index} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                <div className={`px-4 py-3 rounded-2xl max-w-[70%] shadow-sm
                  ${msg.role === "user" ? "bg-black text-white rounded-br-sm" : "bg-white border border-gray-200 rounded-bl-sm"}`}>
                  {msg.role === "user" ? (
                    <div className="whitespace-pre-wrap">{msg.text}</div>
                  ) : msg.data ? (
                    renderBotMessage(msg, index)
                  ) : (
                    <div className="whitespace-pre-wrap">{msg.text}</div>
                  )}
                </div>
              </div>
            ))}

            {/* Loading Indicator */}
            {isLoading && (
              <div className="flex justify-start">
                <div className="bg-white border px-4 py-3 rounded-2xl rounded-bl-sm shadow-sm">
                  <div className="flex items-center space-x-2">
                    <div className="animate-bounce w-2 h-2 bg-gray-400 rounded-full"></div>
                    <div className="animate-bounce w-2 h-2 bg-gray-400 rounded-full delay-150"></div>
                    <div className="animate-bounce w-2 h-2 bg-gray-400 rounded-full delay-300"></div>
                  </div>
                </div>
              </div>
            )}

            <div ref={bottomRef}></div>
          </div>

          {/* Input Area */}
          <div className="p-4 border-t bg-white flex items-center gap-3">
            <textarea
              className="flex-1 resize-none border border-gray-300 rounded-xl px-3 py-2 focus:ring-2 focus:ring-black focus:outline-none h-12"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask something..."
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  sendQuery();
                }
              }}
            />

            <button
              onClick={sendQuery}
              disabled={isLoading || !question.trim()}
              className="px-6 py-2 bg-black text-white rounded-xl hover:bg-gray-800 disabled:opacity-50 flex items-center justify-center transition"
            >
              {isLoading ? "..." : "Enter"}
            </button>
          </div>

        </div>
      </div>
    </div>
  );
}

export default App;