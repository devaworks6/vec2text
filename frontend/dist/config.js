/*
 * Runtime settings for Email Summarizer.
 * Edit this file on the server after deploying (it is not bundled), then reload the page.
 *
 * API_BASE_URL: the server that receives POST /eml-process.
 *   - Must be reachable from each user's browser: "localhost" means the user's own computer.
 *   - Example: "http://192.168.11.179:8000"
 *   - "" (empty) sends requests to the server the page is opened from (e.g. /eml-process on Tomcat itself).
 *
 * Document viewer / Attachments tab (paths are resolved against API_BASE_URL; a full URL is used as is):
 *   EXTRACT_BINARY_URL: POST, form fields file_path + page_no → that one page as a PDF.
 *   PARSE_CHUNK_URL:    POST ?uuid=&sha_256=[&page_no=] → { parsed_data, chunked_data }.
 *   ATTACHMENT_PROCESS_URL: POST (JSON) the /eml-process response; called right after summarizing
 *                       so /parse-chunk has data.
 *   EMAILS_URL:         GET {EMAILS_URL} → every processed email id; GET {EMAILS_URL}/{email_id} → one email.
 *   QUESTION_ANSWER_URL: POST {"uuid": "<email uuid>"} → the answered questions shown on the Q&A page.
 */
window.APP_CONFIG = {
  API_BASE_URL: "http://localhost:8000",
  EXTRACT_BINARY_URL: "/extract-binary",
  PARSE_CHUNK_URL: "/parse-chunk",
  ATTACHMENT_PROCESS_URL: "/attachment-process",
  EMAILS_URL: "/emails",
  QUESTION_ANSWER_URL: "/question-answer",
};
