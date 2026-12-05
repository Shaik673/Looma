import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import WorkspacePage from "@/app/workspace/page";

vi.mock("next/link", () => ({
  default: ({ children, href }: { children: React.ReactNode; href: string }) => (
    <a href={href}>{children}</a>
  ),
}));

describe("WorkspacePage", () => {
  it("renders upload and text tabs and validates short text submission", async () => {
    render(<WorkspacePage />);
    expect(screen.getByText("Research Analysis Workspace")).toBeInTheDocument();

    const textTab = screen.getByRole("button", { name: /Paste Scientific Text/i });
    fireEvent.click(textTab);

    const textarea = screen.getByPlaceholderText(/Paste scientific paper abstract/i);
    fireEvent.change(textarea, { target: { value: "Too short" } });

    const submitBtn = screen.getByRole("button", { name: /Upload & Run Full NLP Analysis/i });
    fireEvent.click(submitBtn);

    expect(
      await screen.findByText(/Please paste at least 50 characters of scientific text/i)
    ).toBeInTheDocument();
  });
});
