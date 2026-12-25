-- Seed schema and data for HR/IT Helpdesk Agent
CREATE TABLE IF NOT EXISTS employees (
    employee_id VARCHAR(16) PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(120) NOT NULL,
    phone VARCHAR(32) NOT NULL,
    department VARCHAR(80) NOT NULL,
    role VARCHAR(80) NOT NULL,
    leave_balance INTEGER NOT NULL CHECK (leave_balance >= 0),
    annual_leave_entitlement INTEGER NOT NULL DEFAULT 24 CHECK (annual_leave_entitlement >= 0),
    manager_id VARCHAR(16) REFERENCES employees(employee_id),
    salary_inr INTEGER NOT NULL CHECK (salary_inr >= 0)
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id VARCHAR(32) PRIMARY KEY,
    requester_employee_id VARCHAR(16) NOT NULL,
    category VARCHAR(40) NOT NULL,
    priority VARCHAR(20) NOT NULL DEFAULT 'medium'
        CHECK (priority IN ('low', 'medium', 'high', 'urgent')),
    summary TEXT NOT NULL,
    description TEXT NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'in_progress', 'resolved', 'closed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_employees_manager
    ON employees (manager_id);

CREATE INDEX IF NOT EXISTS idx_tickets_requester_created
    ON tickets (requester_employee_id, created_at DESC);

INSERT INTO employees (
    employee_id, name, email, phone, department, role,
    leave_balance, annual_leave_entitlement, manager_id, salary_inr
) VALUES
    ('E101', 'Alice Rao', 'alice.rao@company.internal', '+91-9820110101', 'Engineering', 'Engineering Manager', 18, 24, NULL, 3200000),
    ('E102', 'Rohan Mehta', 'rohan.mehta@company.internal', '+91-9820110102', 'Engineering', 'Senior Backend Engineer', 14, 24, 'E101', 2100000),
    ('E103', 'Priya Nair', 'priya.nair@company.internal', '+91-9820110103', 'People Operations', 'HR Specialist', 20, 24, NULL, 1650000),
    ('E104', 'Vikram Joshi', 'vikram.joshi@company.internal', '+91-9820110104', 'IT Infrastructure', 'Systems Administrator', 16, 24, NULL, 1750000),
    ('E105', 'Sneha Iyer', 'sneha.iyer@company.internal', '+91-9820110105', 'Product Design', 'Product Designer', 11, 24, 'E101', 1900000)
ON CONFLICT (employee_id) DO NOTHING;
