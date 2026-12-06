import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/500.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./styles.css";
import { HealthProvider } from "./components/health";
import { Layout } from "./components/Layout";
import { AskPage } from "./pages/AskPage";
import { ConfirmSpeakersPage } from "./pages/ConfirmSpeakersPage";
import { GraphPage } from "./pages/GraphPage";
import { MeetingsPage } from "./pages/MeetingsPage";
import { MeetingPage } from "./pages/MeetingPage";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <HealthProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/" element={<MeetingsPage />} />
            <Route path="/meetings/:id" element={<MeetingPage />} />
            <Route path="/jobs/:id/speakers" element={<ConfirmSpeakersPage />} />
            <Route path="/graph" element={<GraphPage />} />
            <Route path="/ask" element={<AskPage />} />
            <Route path="*" element={<MeetingsPage />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </HealthProvider>
  </StrictMode>,
);
