import { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  clearAuthToken,
  fetchCurrentUser,
  fetchOrganizations,
  getAuthToken,
  loginUser,
  registerUser,
  setAuthToken,
} from "../api/client";

const AuthContext = createContext(null);
const ORG_STORAGE_KEY = "supportiq_selected_org_id";

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [organizations, setOrganizations] = useState([]);
  const [selectedOrgId, setSelectedOrgId] = useState(
    () => localStorage.getItem(ORG_STORAGE_KEY) || ""
  );
  const [loading, setLoading] = useState(true);

  const persistSelectedOrganization = (orgId) => {
    setSelectedOrgId(orgId);
    if (orgId) {
      localStorage.setItem(ORG_STORAGE_KEY, orgId);
    } else {
      localStorage.removeItem(ORG_STORAGE_KEY);
    }
  };

  const loadSession = useCallback(async () => {
    const token = getAuthToken();
    if (!token) {
      setUser(null);
      setOrganizations([]);
      persistSelectedOrganization("");
      setLoading(false);
      return;
    }

    try {
      const [me, orgs] = await Promise.all([
        fetchCurrentUser(),
        fetchOrganizations(),
      ]);
      setUser(me);
      setOrganizations(orgs);

      const storedOrgId = localStorage.getItem(ORG_STORAGE_KEY) || "";
      const validOrgId = orgs.some((org) => org.id === storedOrgId)
        ? storedOrgId
        : "";
      persistSelectedOrganization(validOrgId);
    } catch {
      clearAuthToken();
      setUser(null);
      setOrganizations([]);
      persistSelectedOrganization("");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSession();
  }, [loadSession]);

  const login = async (credentials) => {
    const data = await loginUser(credentials);
    setAuthToken(data.access_token);

    try {
      const orgs = await fetchOrganizations();
      setUser(data.user);
      setOrganizations(orgs);

      const storedOrgId = localStorage.getItem(ORG_STORAGE_KEY) || "";
      const validOrgId = orgs.some((org) => org.id === storedOrgId)
        ? storedOrgId
        : "";
      persistSelectedOrganization(validOrgId);
      return data.user;
    } catch (error) {
      clearAuthToken();
      setUser(null);
      setOrganizations([]);
      persistSelectedOrganization("");
      throw error;
    }
  };

  const register = async (payload) => {
    const data = await registerUser(payload);
    setAuthToken(data.access_token);
    setUser(data.user);
    setOrganizations([]);
    persistSelectedOrganization("");
    return data.user;
  };

  const logout = () => {
    clearAuthToken();
    setUser(null);
    setOrganizations([]);
    persistSelectedOrganization("");
  };

  const refreshOrganizations = async () => {
    const orgs = await fetchOrganizations();
    setOrganizations(orgs);

    const currentId = localStorage.getItem(ORG_STORAGE_KEY) || "";
    if (!orgs.some((org) => org.id === currentId)) {
      persistSelectedOrganization("");
    }
    return orgs;
  };

  const selectOrganization = (orgId) => {
    const allowed = organizations.some((org) => org.id === orgId);
    persistSelectedOrganization(allowed ? orgId : "");
  };

  const selectedOrganization =
    organizations.find((org) => org.id === selectedOrgId) || null;

  return (
    <AuthContext.Provider
      value={{
        user,
        organizations,
        selectedOrganization,
        loading,
        login,
        register,
        logout,
        refreshOrganizations,
        selectOrganization,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return ctx;
}
